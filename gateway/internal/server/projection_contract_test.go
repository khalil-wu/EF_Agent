package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/llm"
	"eegagent/gateway/internal/session"
	"eegagent/gateway/internal/worker"
)

func TestProjectionContractPersistsCandidateAndAuthoritativeRunResult(t *testing.T) {
	calls := 0
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		text := "最终交付"
		if calls == 1 {
			text = "待修订草稿"
		}
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\ndata: [DONE]\n\n", text)
	}))
	defer model.Close()
	checks := 0
	cfg := agent.Config{LLM: llm.New(model.URL, "", "test"),
		SystemFn: func(*agent.Session) string { return "SYS" }, FileCtxFn: func(*agent.Session) string { return "CTX" },
		Hooks: agent.Hooks{FinishTurn: func(context.Context, *agent.Session, string) (bool, string) {
			checks++
			return checks == 1, "请核对后交付"
		}}}
	storage := t.TempDir()
	s := New(cfg, nil, storage)
	h := s.Routes()
	id := create(t, h)
	response := request(t, h, "POST", "/sessions/"+id+"/messages", `{"text":"任务"}`)
	if response.Code != 200 || !strings.Contains(response.Body.String(), `"phase":"candidate"`) {
		t.Fatal(response.Code, response.Body.String())
	}
	var terminal agent.RunRecord
	var completed []agent.Event
	terminalPosition, savedPosition := -1, -1
	for index, line := range strings.Split(response.Body.String(), "\n") {
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var event agent.Event
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &event); err != nil {
			t.Fatal(err)
		}
		switch event.Type {
		case "message_completed":
			completed = append(completed, event)
		case "run_finished":
			terminalPosition = index
			if err := json.Unmarshal(event.Result, &terminal); err != nil {
				t.Fatal(err)
			}
		case "session_saved":
			savedPosition = index
		}
	}
	if len(completed) != 2 || completed[0].Phase != "candidate" || completed[0].Text != "待修订草稿" ||
		completed[1].Phase != "final_answer" || completed[1].Text != "最终交付" {
		t.Fatalf("candidate/final lifecycle lost: %+v", completed)
	}
	if terminal.Status != "completed" || terminal.FinalMessageID != completed[1].MessageID ||
		len(terminal.MessageIDs) != 2 || terminalPosition < 0 || terminalPosition >= savedPosition {
		t.Fatalf("saving and run completion were conflated: %+v", terminal)
	}
	loaded, err := session.Load(storage, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded.Runs) != 1 || loaded.Runs[0].FinalMessageID != terminal.FinalMessageID ||
		loaded.Messages[0].Origin != "user" || loaded.Messages[2].Origin != "harness" {
		t.Fatalf("persisted history differs from live projection: %+v", loaded)
	}
}

func TestSignalPreviewIsSessionScopedAndDoesNotExecuteAPlotTool(t *testing.T) {
	reads := 0
	image := "\x89PNG\r\n\x1a\npreview"
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reads++
		if r.Method != "GET" || r.URL.Path != "/artifacts/art_abcdef123456/waveform" {
			t.Errorf("viewer invoked a scientific tool: %s %s", r.Method, r.URL.Path)
		}
		w.Header().Set("Content-Type", "image/png")
		fmt.Fprint(w, image)
	}))
	defer backend.Close()
	storage := t.TempDir()
	directory := filepath.Join(storage, "artifacts")
	if err := os.MkdirAll(directory, 0755); err != nil {
		t.Fatal(err)
	}
	record := []byte(`{"artifact_id":"art_abcdef123456","kind":"normalized_signal","uri":"signal.npy"}`)
	path := filepath.Join(directory, "art_abcdef123456.json")
	if err := os.WriteFile(path, record, 0644); err != nil {
		t.Fatal(err)
	}
	s := New(agent.Config{}, worker.New(backend.URL), storage)
	h := s.Routes()
	id := create(t, h)
	ses := s.sessions[id]
	ses.Artifacts = []json.RawMessage{record}
	s.mu.Lock()
	s.publishLocked(ses)
	s.mu.Unlock()
	response := request(t, h, "GET", "/sessions/"+id+"/artifacts/art_abcdef123456/preview", "")
	if response.Code != 200 || response.Body.String() != image || response.Header().Get("Content-Type") != "image/png" {
		t.Fatal(response.Code, response.Body.String())
	}
	other := create(t, h)
	if response := request(t, h, "GET", "/sessions/"+other+"/artifacts/art_abcdef123456/preview", ""); response.Code != 404 {
		t.Fatal("another conversation can preview this artifact", response.Code)
	}
	after, err := os.ReadFile(path)
	if err != nil || string(after) != string(record) || reads != 1 || len(ses.Artifacts) != 1 || len(ses.Messages) != 0 {
		t.Fatal("viewing changed analysis state", err, reads)
	}
}
