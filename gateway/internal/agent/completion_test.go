package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/llm"
)

func toolCallChunk(t *testing.T, id, name string, args any) string {
	t.Helper()
	raw, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
		map[string]any{"index": 0, "id": id, "function": map[string]any{"name": name, "arguments": string(raw)}}}}}}})
	return string(body)
}

func textChunk(text string) string {
	body, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": text}}}})
	return string(body)
}

func planArgs(statuses ...string) map[string]any {
	steps := []map[string]string{}
	for i, status := range statuses {
		step := map[string]string{"step": []string{"计算 O1/O2 alpha 功率", "导出 CSV 与趋势图"}[i], "status": status}
		if status == "blocked" || status == "cancelled" {
			step["note"] = "缺少视频"
		}
		steps = append(steps, step)
	}
	return map[string]any{"plan": steps}
}

func TestPlanValidationKeepsOneActiveStepAndExplainsClosedGaps(t *testing.T) {
	for _, test := range []struct {
		args   string
		reason string
	}{
		{`{"plan":[]}`, "1–12"},
		{`{"plan":[{"step":"a","status":"in_progress"},{"step":"b","status":"in_progress"}]}`, "最多一个"},
		{`{"plan":[{"step":"a","status":"blocked"}]}`, "note"},
		{`{"plan":[{"step":"a","status":"done"}]}`, "状态"},
		{`{"plan":[{"step":" ","status":"pending"}]}`, "缺少内容"},
	} {
		if _, err := parsePlan(json.RawMessage(test.args)); err == nil || !strings.Contains(err.Error(), test.reason) {
			t.Fatalf("%s: %v", test.args, err)
		}
	}
	steps, err := parsePlan(json.RawMessage(`{"plan":[{"step":"a","status":"completed"},{"step":"b","status":"cancelled","note":"用户改变范围"}]}`))
	if err != nil || len(openSteps(steps)) != 0 {
		t.Fatal(steps, err)
	}
}

func TestOpenPlanReturnsCandidateAnswerUntilStepsAreClosed(t *testing.T) {
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "p1", "update_plan", planArgs("in_progress", "pending"))),
		sse(textChunk("已完成分析。")),
		sse(toolCallChunk(t, "p2", "update_plan", planArgs("completed", "blocked"))),
		sse(textChunk("alpha 功率已算完；趋势图因缺少视频未生成。")),
	})
	cfg := Config{LLM: c, Executor: &fakeExec{}, AllTools: map[string]contracts.ToolDefinition{},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(2)}}
	s := &Session{ID: "t", Mode: contracts.ModeReadonly}
	var events []Event
	final, err := Run(context.Background(), cfg, s, "计算 alpha 功率并导出", func(e Event) { events = append(events, e) })
	if err != nil {
		t.Fatal(err)
	}
	if final != "alpha 功率已算完；趋势图因缺少视频未生成。" {
		t.Fatalf("final=%q", final)
	}
	reflections := 0
	for _, message := range s.Messages {
		if message.Role == "user" && strings.HasPrefix(message.Content, "<reflection>") {
			reflections++
			if !strings.Contains(message.Content, "计算 O1/O2 alpha 功率（in_progress）") || !strings.Contains(message.Content, "导出 CSV 与趋势图（pending）") {
				t.Fatalf("reflection does not name the open steps: %s", message.Content)
			}
		}
	}
	if reflections != 1 || s.Plan[0].Status != "completed" || s.Plan[1].Status != "blocked" {
		t.Fatalf("reflections=%d plan=%+v", reflections, s.Plan)
	}
	created := 0
	for _, event := range events {
		if event.Type == "reflection_created" {
			created++
		}
	}
	if created != 1 {
		t.Fatalf("reflection events=%d", created)
	}
}

func TestCompletionCheckStopsAfterItsBudget(t *testing.T) {
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "p1", "update_plan", planArgs("in_progress"))),
		sse(textChunk("第一版回答。")),
		sse(textChunk("第二版回答。")),
	})
	cfg := Config{LLM: c, Executor: &fakeExec{}, AllTools: map[string]contracts.ToolDefinition{},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(1)}}
	s := &Session{ID: "t", Mode: contracts.ModeReadonly}
	final, err := Run(context.Background(), cfg, s, "分析", func(Event) {})
	if err != nil || final != "第二版回答。" {
		t.Fatalf("final=%q err=%v", final, err)
	}
}

func TestCompletionCheckFlagsOnlyIdentifiersAbsentFromTheSession(t *testing.T) {
	s := &Session{
		Manifests: []*contracts.Manifest{{ManifestID: "sig_0a1b2c3d"}},
		Artifacts: []json.RawMessage{json.RawMessage(`{"artifact_id":"art_aaaaaa111111"}`)},
		Sources:   map[string]json.RawMessage{"k_cccccc333333": json.RawMessage(`{}`)},
		Messages:  []llm.Message{{Role: "tool", Content: `{"artifact":{"artifact_id":"art_dddddd444444"}}`}, {Role: "assistant", Content: "见 art_eeeeee555555"}},
		runSeq:    1,
	}
	answer := "图 ![功率](artifact://art_aaaaaa111111)，表 art_dddddd444444，记录 sig_0a1b2c3d，依据 [k_cccccc333333]，另见 art_bbbbbb222222 与 art_eeeeee555555。"
	cont, injected := CompletionCheck(2)(context.Background(), s, answer)
	if !cont || !strings.Contains(injected, "art_bbbbbb222222") || !strings.Contains(injected, "art_eeeeee555555") {
		t.Fatalf("cont=%v injected=%s", cont, injected)
	}
	for _, real := range []string{"art_aaaaaa111111", "art_dddddd444444", "sig_0a1b2c3d", "k_cccccc333333"} {
		if strings.Contains(injected, real) {
			t.Fatalf("existing identifier reported as unknown: %s", real)
		}
	}
	s.Messages = append(s.Messages, llm.Message{Role: "user", Content: "<reflection>\n" + injected + "\n</reflection>"})
	if cont, again := CompletionCheck(2)(context.Background(), s, "仍然引用 art_bbbbbb222222。"); !cont || !strings.Contains(again, "art_bbbbbb222222") {
		t.Fatalf("an identifier quoted by the reflection became known: %v %s", cont, again)
	}
	if cont, _ := CompletionCheck(2)(context.Background(), &Session{runSeq: 1}, "交付完成，没有引用编号。"); cont {
		t.Fatal("a clean answer must not be sent back")
	}
}

func TestEarlierRequestPlanDoesNotHoldANewRequestOpen(t *testing.T) {
	s := &Session{Plan: []PlanStep{{Step: "旧任务", Status: "pending"}}, planRun: 1, runSeq: 2}
	if cont, _ := CompletionCheck(2)(context.Background(), s, "你好，这是新的问题的回答。"); cont {
		t.Fatal("a plan from an earlier request must not force continuation")
	}
	if planContext(s) != "" {
		t.Fatal("stale plan should not be injected into the current request")
	}
	s.planRun = 2
	if !strings.Contains(planContext(s), "[pending] 旧任务") {
		t.Fatal(planContext(s))
	}
}

func TestPlanToolIsVisibleInEveryToolInterface(t *testing.T) {
	cfg := Config{AllTools: map[string]contracts.ToolDefinition{}}
	found := false
	for _, spec := range visibleToolSpecs(cfg, &Session{}) {
		found = found || spec.Function.Name == "update_plan"
	}
	if !found {
		t.Fatal("update_plan missing from tool specs")
	}
}

func TestCompletionCheckCatchesPlaceholderAndSuffixedArtifactLinks(t *testing.T) {
	s := &Session{Messages: []llm.Message{{Role: "tool", Content: `{"artifact":{"id":"art_fdca2a977b2c"}}`}}}
	for _, answer := range []string{
		"![功率谱](artifact://art_80e85f59_psd)",
		"![功率谱](artifact://art_...)",
	} {
		if unknown := s.unknownReferences(answer); len(unknown) == 0 {
			t.Fatalf("fabricated link was accepted: %s", answer)
		}
	}
	if unknown := s.unknownReferences("![功率谱](artifact://art_fdca2a977b2c)"); len(unknown) != 0 {
		t.Fatalf("a real artifact link was rejected: %v", unknown)
	}
}

func TestCompletionCheckReturnsAnnouncedButUnexecutedWork(t *testing.T) {
	check := CompletionCheck(2)
	s := &Session{Messages: []llm.Message{{Role: "user", Content: "画一下功率谱"}}}
	s.runStart = 0
	if cont, reason := check(context.Background(), s, "主要是 alpha 节律。我先绘制全段功率谱确认主峰。"); !cont || !strings.Contains(reason, "尚未调用任何工具") {
		t.Fatalf("an announced but unexecuted step ended the run: %v %q", cont, reason)
	}
	done := &Session{Messages: []llm.Message{{Role: "user", Content: "画一下功率谱"}, {Role: "tool", Content: `{"status":"ok"}`}}}
	if cont, _ := check(context.Background(), done, "我先绘制了功率谱，主峰在 11 Hz。"); cont {
		t.Fatal("a run that executed tools was sent back for wording alone")
	}
	refusal := &Session{Messages: []llm.Message{{Role: "user", Content: "算一下左右额叶 alpha 不对称"}}}
	if cont, _ := check(context.Background(), refusal, "无法计算：通道名为 ch1–ch8。请提供电极映射。收到映射后，我将用 8–13 Hz 计算 ln(P_右) − ln(P_左)。"); cont {
		t.Fatal("a refusal with a conditional follow-up plan was sent back as unexecuted work")
	}
	answer := &Session{Messages: []llm.Message{{Role: "user", Content: "FAA 怎么算？"}}}
	if cont, _ := check(context.Background(), answer, "FAA = ln(右 α) − ln(左 α)。"); cont {
		t.Fatal("a direct knowledge answer without tools was sent back")
	}
}

func TestIdenticalFailingCallsStopBeingReexecuted(t *testing.T) {
	failed := `{"status":"error","error":{"code":"missing_argument","message":"缺少 manifest_id"}}`
	call := func(id, args string) llm.ToolCall {
		c := llm.ToolCall{ID: id}
		c.Function.Name, c.Function.Arguments = "analyze_signal", args
		return c
	}
	s := &Session{Messages: []llm.Message{
		{Role: "assistant", ToolCalls: []llm.ToolCall{call("a", `{"end_s":12}`)}},
		{Role: "tool", ToolCallID: "a", Content: failed},
		{Role: "assistant", ToolCalls: []llm.ToolCall{call("b", `{ "end_s": 12 }`)}},
		{Role: "tool", ToolCallID: "b", Content: failed},
	}}
	executed := false
	cfg := Config{Hooks: Hooks{BeforeTool: func(context.Context, *Session, ToolCall) (bool, string) { executed = true; return false, "" }}}
	result, isErr := executeOne(context.Background(), cfg, s, ToolCall{ID: "c", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}, func(Event) {})
	if !isErr || executed || !strings.Contains(string(result), "repeated_failure") || !strings.Contains(string(result), "缺少 manifest_id") {
		t.Fatalf("a third identical failing call was executed or lost the last error: %s", result)
	}
	s.Messages = append(s.Messages,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{call("c", `{"end_s":12}`)}},
		llm.Message{Role: "tool", ToolCallID: "c", Content: string(result)})
	if count, last := s.identicalFailures(ToolCall{ID: "z", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}); count != 3 || last != "缺少 manifest_id" {
		t.Fatalf("guard refusals must count but not nest their own message: %d %q", count, last)
	}
	if count, _ := s.identicalFailures(ToolCall{ID: "d", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12,"manifest_id":"sig_123456"}`)}); count != 0 {
		t.Fatal("a corrected call was treated as a repeat")
	}
	s.runStart = len(s.Messages)
	if count, _ := s.identicalFailures(ToolCall{ID: "e", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}); count != 0 {
		t.Fatal("failures from an earlier request blocked a new request")
	}
}
