package contracts

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestPreprocessPlanCompilesOneBandpassWithBothFrequencyLimits(t *testing.T) {
	raw := json.RawMessage(`{
		"source_id":"sig_abcdef","user_quote":"test request","operations":["bandpass","resample"],
		"exact_operations":true,"full_record":true,
		"bandpass_low_hz":1.7,"bandpass_high_hz":37,"bandpass_kind":"butterworth",
		"bandpass_iir_order":5,"zero_phase":true,"resample_hz":96
	}`)
	compiled, err := CompilePreprocessPlan(raw)
	if err != nil {
		t.Fatal(err)
	}
	var args struct {
		Steps        []map[string]any `json:"steps"`
		Requirements struct {
			Steps      []map[string]any `json:"steps"`
			FullRecord bool             `json:"full_record"`
		} `json:"requirements"`
	}
	_ = json.Unmarshal(compiled, &args)
	if len(args.Steps) != 2 || args.Steps[0]["high"] != float64(37) || args.Steps[0]["order"] != float64(5) ||
		args.Steps[0]["method"] != "iir" || args.Requirements.Steps[0]["phase"] != "zero" || !args.Requirements.FullRecord {
		t.Fatalf("frequency/order were lost or became extra operations: %s", compiled)
	}
}

func TestChosenParametersAndAddedOperationsDoNotBecomeUserRequirements(t *testing.T) {
	compiled, err := CompilePreprocessPlan(json.RawMessage(`{
		"source_id":"sig_abcdef","user_quote":"resample; choose other processing",
		"operations":["bandpass","resample"],"exact_operations":false,
		"user_operations":["resample"],"full_record":false,"resample_hz":100,
		"chosen":{"bandpass_low_hz":2,"bandpass_high_hz":36,"bandpass_kind":"butterworth","bandpass_iir_order":3}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var args struct {
		Steps        []map[string]any `json:"steps"`
		Requirements struct {
			Steps []map[string]any `json:"steps"`
		} `json:"requirements"`
	}
	_ = json.Unmarshal(compiled, &args)
	if args.Steps[0]["order"] != float64(3) || len(args.Requirements.Steps) != 1 ||
		args.Requirements.Steps[0]["op"] != "resample" {
		t.Fatalf("choices became hard requirements: %s", compiled)
	}
}

func TestPreprocessPlanRejectsAmbiguousOrIgnoredParameters(t *testing.T) {
	for _, test := range []struct {
		body, reason string
	}{
		{`"operations":["bandpass"],"bandpass_low_hz":2`, "成对"},
		{`"operations":["bandpass","bandpass"],"bandpass_low_hz":2,"bandpass_high_hz":36,"bandpass_kind":"butterworth"`, "重复"},
		{`"operations":["bandpass"],"bandpass_low_hz":2,"bandpass_high_hz":36,"bandpass_kind":"fir","bandpass_iir_order":4`, "FIR"},
		{`"operations":["resample"],"resample_hz":96,"notch_q":30`, "不能静默忽略"},
		{`"operations":["resample"],"resample_hz":96,"step_index":1`, "unknown field"},
		{`"operations":["bandpass"],"bandpass_low_hz":2,"bandpass_high_hz":36,"bandpass_kind":"butterworth","chosen":{"bandpass_low_hz":3}`, "不能同时"},
	} {
		_, err := CompilePreprocessPlan(json.RawMessage(`{"source_id":"sig_abcdef","user_quote":"request","exact_operations":true,"full_record":false,` + test.body + `}`))
		if err == nil || !strings.Contains(err.Error(), test.reason) {
			t.Fatalf("%s: %v", test.body, err)
		}
	}
}

func TestFIRPlanDoesNotInventAnIIROrder(t *testing.T) {
	compiled, err := CompilePreprocessPlan(json.RawMessage(`{
		"source_id":"sig_abcdef","user_quote":"FIR request","operations":["bandpass"],
		"exact_operations":true,"full_record":false,
		"bandpass_kind":"fir","bandpass_low_hz":1,"bandpass_high_hz":39
	}`))
	if err != nil || strings.Contains(string(compiled), `"order"`) {
		t.Fatalf("valid FIR plan acquired an IIR order: %s %v", compiled, err)
	}
}

func TestPreprocessPlanMergesEqualRedundancyWithoutLosingUserConstraints(t *testing.T) {
	compiled, err := CompilePreprocessPlan(json.RawMessage(`{
		"source_id":"sig_123456","user_quote":"average reference","operations":["pick_channels","rereference"],
		"exact_operations":true,"full_record":true,"select_channels":["C4","C3"],"reference_method":"car",
		"chosen":{"select_channels":["C4","C3"],"reference_method":"car"}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var result struct {
		Steps        []map[string]any `json:"steps"`
		Requirements struct {
			Steps []map[string]any `json:"steps"`
		} `json:"requirements"`
	}
	_ = json.Unmarshal(compiled, &result)
	if len(result.Steps) != 2 || result.Steps[1]["method"] != "car" ||
		result.Requirements.Steps[1]["method"] != "car" || len(result.Requirements.Steps) != 2 {
		t.Fatalf("deduplication changed execution or removed the declared constraint: %s", compiled)
	}
}

func TestCropOperationCompilesAndValidatesBounds(t *testing.T) {
	compiled, err := CompilePreprocessPlan(json.RawMessage(`{
		"source_id":"sig_123456","user_quote":"截取 3 到 63 秒并带通滤波",
		"operations":["crop","bandpass"],"exact_operations":true,"full_record":false,
		"crop_start_s":3,"crop_end_s":63,
		"bandpass_kind":"butterworth","bandpass_low_hz":4,"bandpass_high_hz":45,"chosen_iir_order":4
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Steps        []map[string]any `json:"steps"`
		Requirements struct {
			Steps []map[string]any `json:"steps"`
		} `json:"requirements"`
	}
	_ = json.Unmarshal(compiled, &out)
	if len(out.Steps) != 2 || out.Steps[0]["op"] != "crop" || out.Steps[0]["start_s"] != float64(3) || out.Steps[0]["end_s"] != float64(63) {
		t.Fatalf("crop step compiled incorrectly: %s", compiled)
	}
	if _, err := CompilePreprocessPlan(json.RawMessage(`{
		"source_id":"sig_123456","user_quote":"bad crop","operations":["crop"],
		"exact_operations":true,"full_record":false,"crop_start_s":30,"crop_end_s":10
	}`)); err == nil || !strings.Contains(err.Error(), "大于") {
		t.Fatalf("inverted crop bounds should fail: %v", err)
	}
}
