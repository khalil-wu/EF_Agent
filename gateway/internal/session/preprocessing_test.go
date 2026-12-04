package session

import (
	"testing"

	"eegagent/gateway/internal/agent"
)

func TestProcessingContractAndPartialProgressSurviveRestart(t *testing.T) {
	storage := t.TempDir()
	original := &agent.Session{ID: "ses_abcdef123456", PreprocessRequest: "先滤波，再重采样", Preprocessing: []*agent.PreprocessState{
		{SourceID: "sig_123456", Requirements: agent.PreprocessRequirements{
			Quote: "先滤波，再重采样", ExactSteps: true, Steps: []map[string]any{{"op": "bandpass"}, {"op": "resample"}},
		}, Lineage: map[string]int{"sig_123456": 0, "art_aaaaaa": 1}},
	}}
	if err := Save(storage, original); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(storage, original.ID, nil)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.PreprocessRequest != original.PreprocessRequest || len(loaded.Preprocessing) != 1 ||
		loaded.Preprocessing[0].Lineage["art_aaaaaa"] != 1 || loaded.Preprocessing[0].Requirements.Quote != "先滤波，再重采样" {
		t.Fatalf("lost partial progress or original requirement: %+v", loaded.Preprocessing)
	}
}
