package session

import (
	"testing"
	"time"

	"eegagent/gateway/internal/agent"
)

func TestRecoveryRecordsProcessExitInsteadOfUserCancellation(t *testing.T) {
	storage := t.TempDir()
	s := &agent.Session{ID: "ses_abcdef", Running: true, Runs: []*agent.RunRecord{
		{ID: "run_active", Status: "running", StartedAt: time.Now(), MessageIDs: []string{"msg_draft"}},
	}}
	if err := Save(storage, s); err != nil {
		t.Fatal(err)
	}
	restored, err := Load(storage, s.ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !restored.LastStopped || restored.LastStopReason != "process_exit" || restored.Runs[0].Status != "interrupted" ||
		restored.Runs[0].Reason != "process_exit" || restored.Runs[0].MessageIDs[0] != "msg_draft" {
		t.Fatalf("process recovery masquerades as user cancellation: %+v", restored)
	}
}
