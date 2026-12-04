package prompt

import (
	"strings"
	"testing"

	"eegagent/gateway/internal/contracts"
)

func TestCompactCompatKeepsUsableModelsAndCountsTheRest(t *testing.T) {
	ms := []*contracts.Manifest{{ManifestID: "sig_1", Compat: []contracts.CompatResult{
		{ModelID: "a", Status: "incompatible", Reasons: []string{"缺 26 个通道"}},
		{ModelID: "b", Status: "mappable", Reasons: []string{"需重采样"}},
		{ModelID: "c", Status: "incompatible", Reasons: []string{"需要视频"}},
	}}}
	text := FileContext(CompactCompat(ms))
	if !strings.Contains(text, "b: mappable (需重采样)") || !strings.Contains(text, "其余 2 个已登记模型") ||
		strings.Contains(text, "缺 26 个通道") || len(ms[0].Compat) != 3 {
		t.Fatalf("compaction lost usable details, kept noise, or mutated the session manifest:\n%s", text)
	}
}

func TestToolListUsesThePreprocessPlanInterfaceAndDisclosureHint(t *testing.T) {
	defs := map[string]contracts.ToolDefinition{
		"preprocess":        {Name: "preprocess", Description: "按 steps 顺序处理 EEG。"},
		"recognize_emotion": {Name: "recognize_emotion", Description: "情绪识别。"},
	}
	text := toolSnippets(defs, nil, map[string]bool{"recognize_emotion": true})
	if strings.Contains(text, "按 steps 顺序") || !strings.Contains(text, "单份结构化计划") {
		t.Fatalf("system prompt advertises a different preprocess interface than the function schema:\n%s", text)
	}
	if strings.Contains(text, "- recognize_emotion:") || !strings.Contains(text, "read_skill emotion_recognition") {
		t.Fatalf("hidden tools must be replaced by a disclosure hint:\n%s", text)
	}
}
