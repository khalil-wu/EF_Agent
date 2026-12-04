package hooks

import (
	"encoding/json"
	"strings"
	"testing"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/llm"
)

func TestOrderGroundingDoesNotLockModelSelectedDefaults(t *testing.T) {
	for _, request := range []string{
		"对整段仅做3–25 Hz零相位Butterworth带通，阶数由你选择。",
		"Apply a Butterworth bandpass; choose the filter order yourself.",
		"Apply a 2–30 Hz Butterworth bandpass.",
	} {
		s := &agent.Session{PreprocessRequest: request}
		call, err := groundPreprocessOrder(s, agent.ToolCall{Args: json.RawMessage(`{
			"source_id":"sig_123456","user_quote":"request","operations":["bandpass"],"exact_operations":true,"full_record":true,
			"bandpass_low_hz":3,"bandpass_high_hz":25,"bandpass_kind":"butterworth","bandpass_iir_order":4
		}`)})
		if err != nil {
			t.Fatal(err)
		}
		compiled, err := contracts.CompilePreprocessPlan(call.Args)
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
		if out.Steps[0]["order"] != float64(4) || out.Requirements.Steps[0]["order"] != nil {
			t.Fatalf("execution changed or model choice became a user constraint: %s", compiled)
		}
	}
}

func TestOrderGroundingPreservesExplicitOrdersAndRejectsSubstitution(t *testing.T) {
	for _, test := range []struct {
		request string
		order   int
	}{
		{"请做三阶零相位Butterworth带通。", 3},
		{"带通滤波器阶数为十二。", 12},
		{"Use a seventh-order Butterworth bandpass.", 7},
		{"Use an IIR filter, filter order=9.", 9},
	} {
		s := &agent.Session{PreprocessRequest: test.request}
		body, _ := json.Marshal(map[string]any{"operations": []string{"bandpass"}, "chosen_iir_order": test.order})
		call, err := groundPreprocessOrder(s, agent.ToolCall{Args: body})
		if err != nil {
			t.Fatal(err)
		}
		var grounded map[string]any
		_ = json.Unmarshal(call.Args, &grounded)
		if grounded["bandpass_iir_order"] != float64(test.order) || grounded["chosen_iir_order"] != nil {
			t.Fatalf("explicit order was treated as optional: %s", call.Args)
		}
		body, _ = json.Marshal(map[string]any{"operations": []string{"bandpass"}, "chosen_iir_order": test.order + 1})
		if _, err := groundPreprocessOrder(s, agent.ToolCall{Args: body}); err == nil {
			t.Fatal("user order was silently substituted:", test.request)
		}
	}
}

func TestOrderGroundingDoesNotApplyHistoricalOrDerivativeOrdersToUnrelatedSteps(t *testing.T) {
	s := &agent.Session{PreprocessRequest: "把上次四阶Butterworth结果重采样到100 Hz。"}
	raw := json.RawMessage(`{"operations":["resample"],"resample_hz":100}`)
	call, err := groundPreprocessOrder(s, agent.ToolCall{Args: raw})
	if err != nil || strings.Contains(string(call.Args), "iir_order") {
		t.Fatal("resampling was changed into another filtering operation")
	}
	if len(explicitFilterOrders("计算一阶差分的Hjorth，然后进行Butterworth带通。")) != 0 {
		t.Fatal("derivative order was mistaken for filter order")
	}
}

func TestOrderInheritanceRequiresAnActualPreviousUserQuote(t *testing.T) {
	for _, genuine := range []bool{true, false} {
		user := "请做三阶Butterworth带通。"
		if !genuine {
			user = "请做Butterworth带通，阶数自行选择。"
		}
		previous := llm.ToolCall{}
		previous.Function.Name = "preprocess"
		previous.Function.Arguments = `{"bandpass_iir_order":3,"user_quote":"请做三阶Butterworth带通。"}`
		s := &agent.Session{PreprocessRequest: "重采样到100 Hz，其余不变。", Messages: []llm.Message{
			{Role: "user", Content: user},
			{Role: "assistant", ToolCalls: []llm.ToolCall{previous}},
		}}
		call, err := groundPreprocessOrder(s, agent.ToolCall{Args: []byte(`{"operations":["bandpass"],"bandpass_iir_order":3}`)})
		if err != nil {
			t.Fatal(err)
		}
		var fields map[string]any
		_ = json.Unmarshal(call.Args, &fields)
		if (fields["bandpass_iir_order"] != nil) != genuine {
			t.Fatalf("inherited a fabricated requirement or lost a grounded one: %s", call.Args)
		}
	}
}

func TestGroundedAverageReferenceDoesNotAddAnUnrequestedNotch(t *testing.T) {
	s := &agent.Session{PreprocessRequest: "完整记录仅做平均重参考，然后三阶零相位Butterworth带通，不增加其他操作。"}
	call, err := groundPreprocessOrder(s, agent.ToolCall{Args: json.RawMessage(`{
		"source_id":"sig_123456","user_quote":"request","operations":["rereference","bandpass"],
		"exact_operations":true,"full_record":true,"notch_hz":50,
		"bandpass_kind":"butterworth","bandpass_low_hz":2,"bandpass_high_hz":32,
		"chosen":{"reference_method":"car","zero_phase":true}
	}`)})
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := contracts.CompilePreprocessPlan(call.Args)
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
	if len(out.Steps) != 2 || out.Steps[0]["method"] != "car" ||
		out.Requirements.Steps[0]["method"] != "car" || strings.Contains(string(compiled), "notch") {
		t.Fatalf("reference was lost or an unrequested filter was added: %s", compiled)
	}
}

func TestUnrequestedOperationsCannotEnterAnExactPipeline(t *testing.T) {
	s := &agent.Session{PreprocessRequest: "按此完整顺序处理：仅保留C4、C3，平均重参考，2–32 Hz三阶Butterworth带通，再重采样到100 Hz，不额外滤波。"}
	plan := `{"source_id":"sig_123456","user_quote":"q","operations":["pick_channels","rereference","notch","bandpass","resample"],
		"exact_operations":true,"full_record":true,"select_channels":["C4","C3"],"notch_hz":50,
		"bandpass_kind":"butterworth","bandpass_low_hz":2,"bandpass_high_hz":32,"resample_hz":100}`
	if _, err := groundPreprocessOrder(s, agent.ToolCall{Args: json.RawMessage(plan)}); err == nil || !strings.Contains(err.Error(), "notch") {
		t.Fatalf("an unrequested notch was accepted as a user requirement: %v", err)
	}
	asked := &agent.Session{PreprocessRequest: "先做50 Hz陷波，再2–32 Hz Butterworth带通，再重采样到100 Hz，不增加其他处理。"}
	plan = `{"operations":["notch","bandpass","resample"],"exact_operations":true,"notch_hz":50,"bandpass_kind":"butterworth","bandpass_low_hz":2,"bandpass_high_hz":32,"resample_hz":100}`
	if _, err := groundPreprocessOrder(asked, agent.ToolCall{Args: json.RawMessage(plan)}); err != nil {
		t.Fatalf("a requested notch was rejected: %v", err)
	}
}

func TestPartialRequestsKeepModelChosenOperationsOutOfUserClaims(t *testing.T) {
	s := &agent.Session{PreprocessRequest: "重采样到100 Hz后画功率谱。"}
	call, err := groundPreprocessOrder(s, agent.ToolCall{Args: json.RawMessage(`{"operations":["notch","resample"],"exact_operations":false,"user_operations":["notch","resample"],"notch_hz":50,"resample_hz":100}`)})
	if err != nil {
		t.Fatal(err)
	}
	var fields struct {
		Operations     []string `json:"operations"`
		UserOperations []string `json:"user_operations"`
	}
	_ = json.Unmarshal(call.Args, &fields)
	if len(fields.Operations) != 2 || len(fields.UserOperations) != 1 || fields.UserOperations[0] != "resample" {
		t.Fatalf("model choice must still execute but not be claimed as the user's: %s", call.Args)
	}
}

func TestManifestChannelNames1010LeadsAndMainsHzGrounding(t *testing.T) {
	// 1. 50 Hz mains notch without the literal word "陷波" must be accepted, while "0.5-50 Hz 带通" must NOT invent notch.
	sNotch := &agent.Session{PreprocessRequest: "先滤除 50 Hz 干扰，再做 1–40 Hz 四阶 Butterworth 带通，不增加其他处理。"}
	planNotch := `{"source_id":"sig_123456","user_quote":"先滤除 50 Hz 干扰，再做 1–40 Hz 四阶 Butterworth 带通，不增加其他处理。","operations":["notch","bandpass"],"exact_operations":true,"full_record":true,"notch_hz":50,"bandpass_kind":"butterworth","bandpass_low_hz":1,"bandpass_high_hz":40,"bandpass_iir_order":4}`
	if _, err := groundPreprocessOrder(sNotch, agent.ToolCall{Args: json.RawMessage(planNotch)}); err != nil {
		t.Fatalf("50 Hz mains removal was falsely rejected: %v", err)
	}
	sBandOnly := &agent.Session{PreprocessRequest: "仅做 0.5-50 Hz 四阶 Butterworth 带通，不增加其他处理。"}
	if _, err := groundPreprocessOrder(sBandOnly, agent.ToolCall{Args: json.RawMessage(planNotch)}); err == nil {
		t.Fatal("0.5-50 Hz bandpass upper bound falsely authorized an unrequested 50 Hz notch")
	}

	// 2. 10-10 electrodes (FT7, TP8, POz) and custom Manifest.ChannelNames ("EEG_Left", "EEG_Right") must ground pick_channels.
	s1010 := &agent.Session{
		PreprocessRequest: "仅保留 FT7、TP8 和 POz，不增加其他处理。",
		Manifests:         []*contracts.Manifest{{ManifestID: "sig_123456", ChannelNames: []string{"FT7", "TP8", "POz", "Cz"}}},
	}
	planPick := `{"source_id":"sig_123456","user_quote":"仅保留 FT7、TP8 和 POz","operations":["pick_channels"],"exact_operations":true,"full_record":true,"select_channels":["FT7","TP8","POz"]}`
	if _, err := groundPreprocessOrder(s1010, agent.ToolCall{Args: json.RawMessage(planPick)}); err != nil {
		t.Fatalf("10-10 electrode pick rejected: %v", err)
	}
	sCustom := &agent.Session{
		PreprocessRequest: "仅保留 EEG_Left 与 EEG_Right，不增加其他处理。",
		Manifests:         []*contracts.Manifest{{ManifestID: "sig_123456", ChannelNames: []string{"EEG_Left", "EEG_Right", "EOG_1"}}},
	}
	planCustom := `{"source_id":"sig_123456","user_quote":"仅保留 EEG_Left 与 EEG_Right","operations":["pick_channels"],"exact_operations":true,"full_record":true,"select_channels":["EEG_Left","EEG_Right"]}`
	if _, err := groundPreprocessOrder(sCustom, agent.ToolCall{Args: json.RawMessage(planCustom)}); err != nil {
		t.Fatalf("manifest-grounded custom channel names rejected: %v", err)
	}
}
