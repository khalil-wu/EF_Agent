package eeg

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"eegagent/gateway/internal/artifacts"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/harness"
)

type PreprocessCompiledCall struct {
	SourceID     string                  `json:"source_id"`
	Steps        []map[string]any        `json:"steps"`
	Requirements *PreprocessRequirements `json:"requirements"`
}

var (
	preprocessFields = map[string]map[string]bool{
		"crop":            {"start_s": true, "end_s": true},
		"pick_eeg":        {},
		"pick_channels":   {"channels": true},
		"rereference":     {"method": true, "channel": true},
		"notch":           {"freq": true, "q": true, "phase": true},
		"bandpass":        {"low": true, "high": true, "method": true, "order": true, "phase": true},
		"resample":        {"target_hz": true},
		"remove_baseline": {"seconds": true, "drop": true},
		"normalize":       {"method": true},
	}
	preprocessManifestID = regexp.MustCompile(`^sig_[0-9a-f]{6,}$`)
	provBandpassStepRe   = regexp.MustCompile(`^bandpass_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)(?:_fir)?$`)
	provNotchStepRe      = regexp.MustCompile(`^notch_([0-9]+(?:\.[0-9]+)?)(?:_.*)?$`)
)

// FillRecordIDAndSanitize fills unambiguous manifest_id defaults and strips unfounded dataset presets.
func FillRecordIDAndSanitize(defs map[string]contracts.ToolDefinition, manifests []*contracts.Manifest, userPrompt, toolName string, rawArgs json.RawMessage) (json.RawMessage, error) {
	var schema struct {
		Properties map[string]json.RawMessage `json:"properties"`
	}
	_ = json.Unmarshal(defs[toolName].InputSchema, &schema)
	if schema.Properties["manifest_id"] == nil || schema.Properties["path"] == nil {
		return rawArgs, nil
	}
	var args map[string]json.RawMessage
	if json.Unmarshal(rawArgs, &args) != nil {
		return rawArgs, nil
	}
	if args == nil {
		args = map[string]json.RawMessage{}
	}
	hasManifest := hasNonEmptyJSONArg(args["manifest_id"])
	hasPath := hasNonEmptyJSONArg(args["path"])
	if !hasManifest {
		delete(args, "manifest_id")
	}
	if !hasPath {
		delete(args, "path")
	}
	sanitizeUnfoundedMetadata(manifests, userPrompt, args)
	if hasManifest || hasPath {
		out, _ := json.Marshal(args)
		return out, nil
	}
	var records []*contracts.Manifest
	for _, m := range manifests {
		if m != nil && m.Modality == "eeg" {
			records = append(records, m)
		}
	}
	switch len(records) {
	case 0:
		out, _ := json.Marshal(args)
		return out, nil
	case 1:
		args["manifest_id"], _ = json.Marshal(records[0].ManifestID)
		out, _ := json.Marshal(args)
		return out, nil
	}
	candidates := make([]string, len(records))
	for i, m := range records {
		candidates[i] = fmt.Sprintf("%s（%s）", m.ManifestID, m.OriginalName)
	}
	return rawArgs, fmt.Errorf("%s 需要指明记录：会话中有多条 EEG 记录，在 manifest_id 中填写其中一个：%s", toolName, strings.Join(candidates, "、"))
}

func hasNonEmptyJSONArg(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return false
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return strings.TrimSpace(text) != ""
	}
	return true
}

func sanitizeUnfoundedMetadata(manifests []*contracts.Manifest, userPrompt string, args map[string]json.RawMessage) {
	rawMeta, ok := args["eeg_metadata"]
	if !ok || len(rawMeta) == 0 {
		return
	}
	var meta map[string]json.RawMessage
	if json.Unmarshal(rawMeta, &meta) != nil || len(meta) == 0 {
		return
	}
	changed := false
	for _, key := range []string{"dataset", "reference", "task_mode"} {
		var val string
		if json.Unmarshal(meta[key], &val) == nil && (strings.TrimSpace(val) == "" || strings.EqualFold(strings.TrimSpace(val), "unknown")) {
			delete(meta, key)
			changed = true
		}
	}
	var prep string
	if json.Unmarshal(meta["preprocessing"], &prep) == nil {
		contextText := strings.ToLower(userPrompt)
		for _, m := range manifests {
			if m != nil {
				contextText += " " + strings.ToLower(m.Dataset) + " " + strings.ToLower(m.OriginalName)
			}
		}
		if (prep == "eav_raw" && !strings.Contains(contextText, "eav")) ||
			(prep == "deap_official_preprocessed" && !strings.Contains(contextText, "deap")) {
			delete(meta, "preprocessing")
			changed = true
		}
	}
	if !changed {
		return
	}
	if len(meta) == 0 {
		delete(args, "eeg_metadata")
	} else {
		args["eeg_metadata"], _ = json.Marshal(meta)
	}
}

// CheckStaleInputGate blocks tool calls whose input artifact or manifest has been marked Stale in the DAG.
func CheckStaleInputGate(ledger *harness.ExecutionEvidenceLedger, rawArgs json.RawMessage) (bool, string) {
	if ledger == nil || len(ledger.Artifacts) == 0 {
		return false, ""
	}
	var m map[string]any
	if json.Unmarshal(rawArgs, &m) != nil {
		return false, ""
	}
	for _, key := range []string{"source_id", "windows_id", "features_id", "artifact_id"} {
		id, ok := m[key].(string)
		if !ok || !strings.HasPrefix(id, "art_") {
			continue
		}
		if node := ledger.Artifacts[id]; node != nil && node.Stale {
			replacement := node.SupersededBy
			if replacement != "" {
				return true, fmt.Sprintf("前置时效门禁拦截：参数 %s=%s 引用的产物已过时（%s），已被新产物 %s 替代；请改用最新产物 %s 继续计算。", key, id, defaultStr(node.StaleReason, "上游参数或范围已修订"), replacement, replacement)
			}
			return true, fmt.Sprintf("前置时效门禁拦截：参数 %s=%s 引用的产物已过时失效，请基于最新上游结果重新生成后再调用。", key, id)
		}
	}
	return false, ""
}

func defaultStr(s, fallback string) string {
	if strings.TrimSpace(s) == "" {
		return fallback
	}
	return s
}

// FindGoalByLineage locates an established PreprocessGoal whose lineage includes source.
func FindGoalByLineage(state *PreprocessDomainState, source string) *PreprocessGoal {
	if state == nil || source == "" {
		return nil
	}
	for _, g := range state.Goals {
		if g != nil && g.Lineage != nil {
			if _, ok := g.Lineage[source]; ok {
				return g
			}
		}
	}
	return nil
}

// CheckPreprocessSource validates that source_id refers to a registered signal manifest or normalized_signal artifact.
// Invalid calls record UnresolvedError without polluting state.Goals with phantom empty entries.
func CheckPreprocessSource(storage string, manifests []*contracts.Manifest, userPrompt string, state *PreprocessDomainState, rawArgs json.RawMessage) string {
	if userPrompt == "" {
		return ""
	}
	var args PreprocessCompiledCall
	_ = json.Unmarshal(rawArgs, &args)
	if FindGoalByLineage(state, args.SourceID) != nil {
		return ""
	}
	for _, manifest := range manifests {
		if manifest != nil && manifest.ManifestID == args.SourceID && manifest.Modality != "video" && manifest.Modality != "image" {
			return ""
		}
	}
	if preprocessManifestID.MatchString(args.SourceID) && storage != "" {
		if _, err := os.Stat(filepath.Join(storage, "manifests", args.SourceID+".json")); err == nil {
			return ""
		}
	}
	if storage != "" {
		if record, err := artifacts.Load(storage, args.SourceID); err == nil && record.Kind == "normalized_signal" {
			return ""
		}
	}
	reason := "preprocess 来源未登记或不是信号；使用 inspect_record/上传结果中的 manifest_id 或 normalized_signal artifact_id"
	if state != nil && len(state.Goals) == 0 {
		state.UnresolvedError = reason
	}
	return reason
}

// CheckPeripheralChannelCARConflict blocks full-montage CAR rereferencing when non-EEG peripheral channels
// (EOG/EMG/ECG/GSR/Stim/Misc) remain in the signal and no prior pick_eeg or pure-EEG pick_channels step was applied.
func CheckPeripheralChannelCARConflict(storage string, manifests []*contracts.Manifest, rawArgs json.RawMessage) (bool, string) {
	var args PreprocessCompiledCall
	if json.Unmarshal(rawArgs, &args) != nil || args.SourceID == "" || len(args.Steps) == 0 {
		return false, ""
	}
	carIdx := -1
	for i, step := range args.Steps {
		op, _ := step["op"].(string)
		if op != "rereference" {
			continue
		}
		method, _ := step["method"].(string)
		method = strings.ToLower(strings.TrimSpace(method))
		if method == "" || method == "car" || method == "average" || method == "avg" || method == "common_average" {
			carIdx = i
			break
		}
	}
	if carIdx < 0 {
		return false, ""
	}
	channelTypesByName, hasNonEEG := resolveSourceChannelTypes(storage, manifests, args.SourceID)
	if !hasNonEEG {
		return false, ""
	}
	for i := 0; i < carIdx; i++ {
		op, _ := args.Steps[i]["op"].(string)
		if op == "pick_eeg" {
			return false, ""
		}
		if op == "pick_channels" {
			picked := extractStringSlice(args.Steps[i]["channels"])
			if len(picked) > 0 && allPickedAreEEG(picked, channelTypesByName) {
				return false, ""
			}
		}
	}
	return true, "前置物理门禁拦截：源记录包含非脑电外周/状态通道（如 EOG/EMG/ECG/GSR/Stim），直接执行平均重参考（CAR）会将外周高幅伪迹混入全脑导联均值。请先在 operations 中前置 pick_eeg 或仅包含 EEG 通道的 pick_channels，再执行 rereference。"
}

func resolveSourceChannelTypes(storage string, manifests []*contracts.Manifest, sourceID string) (map[string]string, bool) {
	byName := map[string]string{}
	hasNonEEG := false
	recordTypes := func(names, types []string) {
		if len(types) == 0 || len(types) != len(names) {
			return
		}
		for i, t := range types {
			tl := strings.ToLower(strings.TrimSpace(t))
			byName[strings.ToLower(strings.TrimSpace(names[i]))] = tl
			if tl != "" && tl != "eeg" {
				hasNonEEG = true
			}
		}
	}
	for _, m := range manifests {
		if m != nil && m.ManifestID == sourceID {
			recordTypes(m.ChannelNames, m.ChannelTypes)
			return byName, hasNonEEG
		}
	}
	if strings.HasPrefix(sourceID, "art_") && storage != "" {
		rec, err := artifacts.Load(storage, sourceID)
		if err != nil {
			return nil, false
		}
		if rec.HasStep("pick_eeg") {
			return nil, false
		}
		var sig struct {
			Names []string `json:"channel_names"`
			Types []string `json:"channel_types"`
		}
		if json.Unmarshal(rec.Signal, &sig) == nil && len(sig.Types) == len(sig.Names) && len(sig.Types) > 0 {
			recordTypes(sig.Names, sig.Types)
			return byName, hasNonEEG
		}
		for _, mid := range rec.SourceManifestIDs {
			for _, m := range manifests {
				if m != nil && m.ManifestID == mid {
					if len(sig.Names) > 0 && len(m.ChannelTypes) == len(m.ChannelNames) {
						parentMap := map[string]string{}
						for i, n := range m.ChannelNames {
							parentMap[strings.ToLower(strings.TrimSpace(n))] = strings.ToLower(strings.TrimSpace(m.ChannelTypes[i]))
						}
						for _, cur := range sig.Names {
							tl := parentMap[strings.ToLower(strings.TrimSpace(cur))]
							byName[strings.ToLower(strings.TrimSpace(cur))] = tl
							if tl != "" && tl != "eeg" {
								hasNonEEG = true
							}
						}
						return byName, hasNonEEG
					}
					recordTypes(m.ChannelNames, m.ChannelTypes)
					return byName, hasNonEEG
				}
			}
		}
	}
	return byName, hasNonEEG
}

func extractStringSlice(v any) []string {
	switch s := v.(type) {
	case []string:
		return s
	case []any:
		var out []string
		for _, item := range s {
			if str, ok := item.(string); ok {
				out = append(out, str)
			}
		}
		return out
	}
	return nil
}

func allPickedAreEEG(picked []string, typesByName map[string]string) bool {
	if len(typesByName) == 0 {
		return true
	}
	for _, ch := range picked {
		t, exists := typesByName[strings.ToLower(strings.TrimSpace(ch))]
		if exists && t != "" && t != "eeg" {
			return false
		}
	}
	return true
}

// BeforePreprocess validates and locks the split-authority preprocessing contract.
// Goals are created in state.Goals ONLY after Quote and Requirements pass validation, eliminating phantom goals.
func BeforePreprocess(userPrompt string, state *PreprocessDomainState, rawArgs json.RawMessage) (bool, string) {
	if userPrompt == "" || state == nil {
		return false, ""
	}
	var args PreprocessCompiledCall
	if err := json.Unmarshal(rawArgs, &args); err != nil || args.SourceID == "" || len(args.Steps) == 0 {
		state.UnresolvedError = "preprocess 需要 source_id 和非空 steps"
		return true, state.UnresolvedError
	}
	goal := FindGoalByLineage(state, args.SourceID)
	if goal == nil {
		if args.Requirements == nil {
			state.UnresolvedError = "首次调用缺少用户约束 requirements，尚未执行"
			return true, "首次 preprocess 请同时填写 requirements：quote 原样摘录当前用户要求，steps 只记录明确要求，exact_steps 表示是否指定完整顺序。它是本次任务的固定约束，不是把拟调用参数抄成要求。"
		}
		if reason := ValidateRequirements(userPrompt, args.Requirements); reason != "" {
			state.UnresolvedError = reason
			return true, reason
		}
		goal = &PreprocessGoal{
			SourceID:     args.SourceID,
			Requirements: *args.Requirements,
			Lineage:      map[string]int{args.SourceID: 0},
		}
		state.Goals = append(state.Goals, goal)
		state.UnresolvedError = ""
	} else {
		if goal.Requirements.Quote == "" {
			if args.Requirements == nil {
				goal.Issues = []string{"首次调用缺少用户约束 requirements，尚未执行"}
				return true, "首次 preprocess 请同时填写 requirements：quote 原样摘录当前用户要求，steps 只记录明确要求，exact_steps 表示是否指定完整顺序。它是本次任务的固定约束，不是把拟调用参数抄成要求。"
			}
			if reason := ValidateRequirements(userPrompt, args.Requirements); reason != "" {
				return true, reason
			}
			goal.Requirements = *args.Requirements
		} else if args.Requirements != nil && !reflect.DeepEqual(*args.Requirements, goal.Requirements) {
			return true, "本次用户的预处理约束已保存，错误恢复不能改写 requirements；修正调用参数而不是降低要求。只有新用户请求才能建立新约束。"
		}
	}
	start, known := goal.Lineage[args.SourceID]
	if !known {
		return true, fmt.Sprintf("处理来源不匹配：本次要求的来源为 %s；只能从该来源或其已核验的中间产物继续", goal.SourceID)
	}
	if _, err := AdvanceRequirements(goal, start, args.Steps, false); err != nil {
		goal.Issues = []string{err.Error()}
		return true, err.Error() + "；请保留用户要求，修正 preprocess 参数后重试。"
	}
	state.UnresolvedError = ""
	return false, ""
}

// ValidateRequirements verifies Quote grounding (tolerant to Markdown backticks/full-width punctuation) and step schemas.
func ValidateRequirements(request string, req *PreprocessRequirements) string {
	if !QuoteContainedInRequest(request, req.Quote) {
		return "requirements.quote 必须原样摘录当前用户请求，不能引用模型计划或错误提示"
	}
	if len(req.Steps) > 32 {
		return "requirements.steps 最多 32 项"
	}
	for _, step := range req.Steps {
		op, _ := step["op"].(string)
		fields, supported := preprocessFields[op]
		if !supported {
			return "不支持的预处理约束 op：" + op
		}
		for key := range step {
			if key != "op" && !fields[key] {
				allowed := []string{"op"}
				for field := range fields {
					allowed = append(allowed, field)
				}
				sort.Strings(allowed)
				return fmt.Sprintf("%s 不能使用字段 %s；该操作只接受 %s。order 仅是 bandpass/IIR 滤波器阶数，不是步骤序号；先后顺序由 steps 数组位置表示。", op, key, strings.Join(allowed, ", "))
			}
		}
	}
	return ""
}

// CheckFeaturePassbandConflict blocks extract_features when requested custom_bands fall completely outside
// the irreversible passband or Nyquist limit of the source signal.
func CheckFeaturePassbandConflict(storageDir string, manifests []*contracts.Manifest, rawArgs json.RawMessage) (bool, string) {
	var a struct {
		WindowsID   string               `json:"windows_id"`
		CustomBands map[string][]float64 `json:"custom_bands"`
		Features    []string             `json:"features"`
	}
	if json.Unmarshal(rawArgs, &a) != nil || a.WindowsID == "" {
		return false, ""
	}
	rec, err := artifacts.Load(storageDir, a.WindowsID)
	if err != nil {
		return false, ""
	}
	// Spatial topology gate for hemisphere asymmetry on unknown channel layouts.
	for _, feat := range a.Features {
		if feat == "asymmetry" {
			for _, mid := range rec.SourceManifestIDs {
				for _, m := range manifests {
					if m != nil && m.ManifestID == mid && m.ChannelLayout != nil && m.ChannelLayout.Source == "unknown" {
						return true, "前置物理条件冲突：源记录通道拓扑未知（channel_layout.source=unknown，非确认解剖电极名），无法直接假定左右对称电极计算半球不对称特征（asymmetry）。请先调用 device_lookup 或向用户确认电极映射。"
					}
				}
			}
		}
	}
	if len(a.CustomBands) == 0 {
		return false, ""
	}
	lowLim := 0.0
	highLim := math.Inf(1)

	// 1. Prefer structured processing_settings and Nyquist from the artifact record and its parent signal.
	extractStructuredBandLimits := func(r *artifacts.Record) {
		if r == nil {
			return
		}
		var sig struct {
			SampleRateHz float64 `json:"sample_rate_hz"`
		}
		if json.Unmarshal(r.Signal, &sig) == nil && sig.SampleRateHz > 0 {
			highLim = math.Min(highLim, sig.SampleRateHz/2.0)
		}
		var sum struct {
			Settings []map[string]any `json:"processing_settings"`
		}
		if json.Unmarshal(r.Summary, &sum) == nil {
			for _, st := range sum.Settings {
				op, _ := st["op"].(string)
				if op == "bandpass" {
					if lo, ok := toFloat(st["low_hz"]); ok {
						lowLim = math.Max(lowLim, lo)
					} else if lo, ok := toFloat(st["low"]); ok {
						lowLim = math.Max(lowLim, lo)
					}
					if hi, ok := toFloat(st["high_hz"]); ok {
						highLim = math.Min(highLim, hi)
					} else if hi, ok := toFloat(st["high"]); ok {
						highLim = math.Min(highLim, hi)
					}
				}
			}
		}
		for _, st := range r.Provenance.Steps {
			if m := provBandpassStepRe.FindStringSubmatch(st); len(m) == 3 {
				if lo, err1 := strconv.ParseFloat(m[1], 64); err1 == nil {
					lowLim = math.Max(lowLim, lo)
				}
				if hi, err2 := strconv.ParseFloat(m[2], 64); err2 == nil {
					highLim = math.Min(highLim, hi)
				}
			}
		}
	}
	extractStructuredBandLimits(rec)
	for _, pid := range rec.ParentArtifactIDs {
		if parent, pErr := artifacts.Load(storageDir, pid); pErr == nil {
			extractStructuredBandLimits(parent)
		}
	}

	// 2. Combine confirmed source Manifest metadata_evidence.
	for _, mid := range rec.SourceManifestIDs {
		for _, m := range manifests {
			if m == nil || m.ManifestID != mid {
				continue
			}
			if m.SampleRateHz != nil && *m.SampleRateHz > 0 {
				highLim = math.Min(highLim, *m.SampleRateHz/2.0)
			}
			if len(m.MetadataEvidence) == 0 {
				continue
			}
			var ev map[string]struct {
				Value  json.RawMessage `json:"value"`
				Source string          `json:"source"`
			}
			if json.Unmarshal(m.MetadataEvidence, &ev) != nil {
				continue
			}
			prep, ok := ev["preprocessing"]
			if !ok || (prep.Source != "file_header" && prep.Source != "user_confirmed") {
				continue
			}
			var preset string
			if json.Unmarshal(prep.Value, &preset) == nil && preset == "deap_official_preprocessed" {
				lowLim = math.Max(lowLim, 4.0)
				highLim = math.Min(highLim, 45.0)
				continue
			}
			var obj struct {
				Highpass *float64  `json:"highpass_hz"`
				Lowpass  *float64  `json:"lowpass_hz"`
				Bandpass []float64 `json:"bandpass_hz"`
			}
			if json.Unmarshal(prep.Value, &obj) == nil {
				if len(obj.Bandpass) == 2 {
					lowLim = math.Max(lowLim, obj.Bandpass[0])
					highLim = math.Min(highLim, obj.Bandpass[1])
				}
				if obj.Highpass != nil {
					lowLim = math.Max(lowLim, *obj.Highpass)
				}
				if obj.Lowpass != nil {
					highLim = math.Min(highLim, *obj.Lowpass)
				}
			}
		}
	}
	if lowLim <= 0 && math.IsInf(highLim, 1) {
		return false, ""
	}
	checked := 0
	for _, edges := range a.CustomBands {
		if len(edges) != 2 {
			return false, ""
		}
		checked++
		if edges[1] > lowLim && edges[0] < highLim {
			return false, ""
		}
	}
	if checked == 0 {
		return false, ""
	}
	desc := fmt.Sprintf("≥%.4g Hz", lowLim)
	if !math.IsInf(highLim, 1) {
		if lowLim > 0 {
			desc = fmt.Sprintf("%.4g–%.4g Hz", lowLim, highLim)
		} else {
			desc = fmt.Sprintf("≤%.4g Hz", highLim)
		}
	}
	return true, fmt.Sprintf("前置物理条件冲突：源信号已完成不可逆滤波或受采样率限制（有效通带 %s），custom_bands 所请求的频带全部位于有效通带外，提取结果仅为滤波器残余响应而非真实脑电节律。请直接向用户说明通带外频段无法恢复，或改提有效通带内的频带。", desc)
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	}
	return 0, false
}

func extractNotchFreqs(r *artifacts.Record) []float64 {
	if r == nil {
		return nil
	}
	var out []float64
	seen := map[float64]bool{}
	add := func(f float64) {
		if f > 0 && !seen[f] {
			seen[f] = true
			out = append(out, f)
		}
	}
	var sum struct {
		Settings []map[string]any `json:"processing_settings"`
	}
	if json.Unmarshal(r.Summary, &sum) == nil {
		for _, st := range sum.Settings {
			if op, _ := st["op"].(string); op == "notch" {
				if f, ok := toFloat(st["freq_hz"]); ok {
					add(f)
				} else if f, ok := toFloat(st["freq"]); ok {
					add(f)
				}
			}
		}
	}
	for _, st := range r.Provenance.Steps {
		if m := provNotchStepRe.FindStringSubmatch(st); len(m) == 2 {
			if f, err := strconv.ParseFloat(m[1], 64); err == nil {
				add(f)
			}
		}
	}
	return out
}

// SanitizeUpdateMetadataArgs normalizes non-contract string preprocessing values on update_record_metadata.
func SanitizeUpdateMetadataArgs(rawArgs json.RawMessage) (json.RawMessage, error) {
	var args map[string]json.RawMessage
	if json.Unmarshal(rawArgs, &args) != nil || len(args) == 0 {
		return rawArgs, nil
	}
	rawPrep, exists := args["preprocessing"]
	if !exists || len(rawPrep) == 0 || strings.TrimSpace(string(rawPrep)) == "null" {
		return rawArgs, nil
	}
	var s string
	if err := json.Unmarshal(rawPrep, &s); err != nil {
		return rawArgs, nil
	}
	norm := strings.ToLower(strings.TrimSpace(s))
	switch norm {
	case "deap_official_preprocessed", "eav_raw":
		return rawArgs, nil
	case "", "unknown", "null":
		delete(args, "preprocessing")
		out, _ := json.Marshal(args)
		return out, nil
	case "raw", "none", "unprocessed", "original", "raw_eeg":
		args["preprocessing"] = json.RawMessage(`{"stage":"raw_unprocessed"}`)
		out, _ := json.Marshal(args)
		return out, nil
	default:
		return rawArgs, fmt.Errorf(`update_record_metadata 的 preprocessing 仅接受已知契约名（deap_official_preprocessed / eav_raw）或 JSON 对象（如 {"bandpass_hz":[0.5,45],"notch_hz":50}），请勿传自由文本`)
	}
}

// CheckManifestArtifactMismatch blocks raw-manifest tools from being mistakenly invoked with an art_ artifact ID.
func CheckManifestArtifactMismatch(defs map[string]contracts.ToolDefinition, toolName string, rawArgs json.RawMessage) (bool, string) {
	def, ok := defs[toolName]
	if !ok {
		return false, ""
	}
	var schema struct {
		Properties map[string]json.RawMessage `json:"properties"`
	}
	if json.Unmarshal(def.InputSchema, &schema) != nil || schema.Properties["manifest_id"] == nil {
		return false, ""
	}
	if schema.Properties["source_id"] != nil || schema.Properties["artifact_id"] != nil {
		return false, ""
	}
	var args struct {
		ManifestID string `json:"manifest_id"`
	}
	if json.Unmarshal(rawArgs, &args) != nil {
		return false, ""
	}
	id := strings.TrimSpace(args.ManifestID)
	if strings.HasPrefix(id, "art_") {
		return true, fmt.Sprintf("参数 manifest_id=%s 为处理产物（art_），但 %s 仅接受原始记录（sig_）；分析处理后信号请改用 segment_signal → extract_features 或 run_python(eeg.load_signal)。", id, toolName)
	}
	return false, ""
}
