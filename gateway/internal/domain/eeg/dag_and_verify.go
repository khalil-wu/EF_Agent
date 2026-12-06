package eeg

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"

	"eegagent/gateway/internal/artifacts"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/harness"
	"eegagent/gateway/internal/llm"
)

// AdvanceRequirements advances the verified step cursor along goal.Requirements.Steps.
func AdvanceRequirements(goal *PreprocessGoal, start int, steps []map[string]any, effective bool) (int, error) {
	required := goal.Requirements.Steps
	next := start
	for _, step := range steps {
		op, _ := step["op"].(string)
		if next < len(required) && required[next]["op"] == op {
			if err := CompareStep(required[next], step, effective); err != nil {
				return start, err
			}
			next++
			continue
		}
		if goal.Requirements.ExactSteps {
			return start, fmt.Errorf("处理顺序不匹配：第 %d 步实际为 %s，要求为 %s", next+1, op, expectedOp(required, next))
		}
		for _, constraint := range required {
			if constraint["op"] == op {
				return start, fmt.Errorf("处理顺序不匹配：%s 重复执行或越过了要求的先后顺序", op)
			}
		}
	}
	return next, nil
}

func expectedOp(steps []map[string]any, index int) string {
	if index >= len(steps) {
		return "流水线结束，不添加额外操作"
	}
	return fmt.Sprint(steps[index]["op"])
}

// CompareStep checks every constrained parameter in expected against actual.
func CompareStep(expected, actual map[string]any, effective bool) error {
	op, _ := expected["op"].(string)
	for key, want := range expected {
		got, present := stepValue(actual, key, effective)
		if key == "method" {
			want, got = canonicalMethod(op, want), canonicalMethod(op, got)
		}
		if !present || !EqualParameter(want, got) {
			return fmt.Errorf("%s.%s 不匹配：要求 %v，实际 %v", op, key, want, got)
		}
	}
	return nil
}

func canonicalMethod(op string, value any) any {
	method, ok := value.(string)
	if !ok {
		return value
	}
	method = strings.ToLower(method)
	if op == "bandpass" && method == "butterworth" {
		return "iir"
	}
	if op == "rereference" && (method == "average" || method == "avg" || method == "common_average") {
		return "car"
	}
	return method
}

func stepValue(step map[string]any, key string, effective bool) (any, bool) {
	op, _ := step["op"].(string)
	if effective {
		aliases := map[string]string{
			"freq":      "freq_hz",
			"low":       "low_hz",
			"high":      "high_hz",
			"target_hz": "output_sample_rate_hz",
			"seconds":   "actual_seconds",
			"start_s":   "actual_start_s",
			"end_s":     "actual_end_s",
		}
		if alias := aliases[key]; alias != "" {
			if value, ok := step[alias]; ok {
				return value, true
			}
		}
	}
	if value, exists := step[key]; exists {
		return value, true
	}
	if effective {
		if key == "phase" && op == "notch" {
			implementation, _ := step["implementation"].(string)
			if strings.Contains(implementation, "filtfilt") {
				return "zero", true
			}
		}
		return nil, false
	}
	defaults := map[string]map[string]any{
		"notch":           {"freq": float64(50), "q": float64(30), "phase": "zero"},
		"bandpass":        {"low": 0.5, "high": float64(50), "method": "iir", "order": float64(4), "phase": "zero"},
		"rereference":     {"method": "car"},
		"remove_baseline": {"seconds": float64(3), "drop": true},
		"normalize":       {"method": "zscore"},
	}
	value, ok := defaults[op][key]
	return value, ok
}

// EqualParameter compares floats with relative tolerance and other values deeply.
func EqualParameter(want, got any) bool {
	if a, ok := want.(float64); ok {
		b, numeric := got.(float64)
		return numeric && math.Abs(a-b) <= 1e-9*math.Max(1, math.Abs(a))
	}
	return reflect.DeepEqual(want, got)
}

// AfterPreprocess verifies the saved .npy payload and effective processing_settings on disk.
func AfterPreprocess(storage string, manifests []*contracts.Manifest, state *PreprocessDomainState, rawArgs, result json.RawMessage, failed bool) (json.RawMessage, bool) {
	if state == nil {
		return result, failed
	}
	var args PreprocessCompiledCall
	_ = json.Unmarshal(rawArgs, &args)
	goal := FindGoalByLineage(state, args.SourceID)
	if goal == nil {
		return result, failed
	}
	if failed {
		goal.Issues = []string{"preprocess 执行报错，尚未产生已核验结果"}
		return result, true
	}
	var out struct {
		Artifact struct {
			ID string `json:"artifact_id"`
		} `json:"artifact"`
	}
	_ = json.Unmarshal(result, &out)
	next, err := VerifyPreprocessArtifact(storage, manifests, goal, args, out.Artifact.ID)
	status := "verified_intermediate"
	if err != nil {
		goal.VerifiedArtifact = ""
		goal.Issues = []string{err.Error()}
		status = "failed"
	} else {
		goal.Lineage[out.Artifact.ID] = next
		goal.Issues = nil
		if next == len(goal.Requirements.Steps) {
			goal.VerifiedArtifact = out.Artifact.ID
			status = "verified"
		}
	}
	var fields map[string]any
	_ = json.Unmarshal(result, &fields)
	if fields == nil {
		fields = map[string]any{}
	}
	fields["preprocess_verification"] = map[string]any{
		"status":                   status,
		"completed_required_steps": next,
		"required_steps":           len(goal.Requirements.Steps),
		"issues":                   goal.Issues,
		"preserved_requirements":   goal.Requirements,
	}
	if err != nil {
		fields["status"] = "error"
		fields["error"] = map[string]any{"code": "preprocess_contract_mismatch", "message": err.Error(), "recoverable": true}
	} else if rec, loadErr := artifacts.Load(storage, out.Artifact.ID); loadErr == nil {
		var warnings []string
		for _, f := range extractNotchFreqs(rec) {
			warnings = append(warnings, fmt.Sprintf("已执行 %.4g Hz 陷波滤波，该频点附近原始信号能量已被不可逆衰减；若下游问题要求仅基于此陷波后信号评估原始 %.4g Hz 工频/窄带污染强弱，属于物理不可观测矛盾，应明确指出无法从已陷波信号评估原始工频强度，不得将陷波后的近零残余解读为原始信号无干扰。", f, f))
		}
		if len(warnings) > 0 {
			pv, _ := fields["preprocess_verification"].(map[string]any)
			if pv != nil {
				pv["spectral_integrity_warnings"] = warnings
			}
		}
	}
	body, _ := json.Marshal(fields)
	return body, err != nil
}

// VerifyPreprocessArtifact validates shape, finiteness, step fidelity, segment bounds, channel order, and SHA-256 on disk.
func VerifyPreprocessArtifact(storage string, manifests []*contracts.Manifest, goal *PreprocessGoal, args PreprocessCompiledCall, id string) (int, error) {
	record, err := artifacts.Load(storage, id)
	if err != nil {
		return 0, fmt.Errorf("无法读取预处理产物：%w", err)
	}
	if record.Kind != "normalized_signal" || !strings.HasPrefix(record.Provenance.CreatedBy, "preprocess@") {
		return 0, fmt.Errorf("产物 %s 不是 preprocess 保存的信号", id)
	}
	var params struct {
		Source string `json:"source"`
	}
	_ = json.Unmarshal(record.Provenance.Params, &params)
	start, known := goal.Lineage[args.SourceID]
	if !known || params.Source != args.SourceID {
		return 0, fmt.Errorf("产物 %s 的真实处理来源与本次调用不一致", id)
	}
	var summary struct {
		Settings []map[string]any `json:"processing_settings"`
		Checks   struct {
			Shape        []int  `json:"shape"`
			ShapeMatches bool   `json:"shape_matches"`
			Finite       bool   `json:"finite"`
			SHA256       string `json:"sha256"`
		} `json:"saved_signal_checks"`
	}
	_ = json.Unmarshal(record.Summary, &summary)
	if !summary.Checks.ShapeMatches || !summary.Checks.Finite ||
		len(record.Shape) != 2 || record.Shape[0] <= 0 || record.Shape[1] <= 0 ||
		!reflect.DeepEqual(summary.Checks.Shape, record.Shape) {
		return 0, fmt.Errorf("产物 %s 缺少有效的存盘数组形状/有限值验收；需 worker preprocess@1.5 或更新版本", id)
	}
	if len(args.Steps) != len(summary.Settings) {
		return 0, fmt.Errorf("产物实际处理步骤数与调用不一致")
	}
	for i, step := range args.Steps {
		if err := CompareStep(step, summary.Settings[i], true); err != nil {
			return 0, err
		}
	}
	next, err := AdvanceRequirements(goal, start, summary.Settings, true)
	if err != nil {
		return 0, err
	}
	var signal struct {
		Names    []string         `json:"channel_names"`
		Rate     float64          `json:"sample_rate_hz"`
		Segments []map[string]any `json:"segments"`
	}
	_ = json.Unmarshal(record.Signal, &signal)
	if signal.Rate <= 0 || len(signal.Names) != record.Shape[0] {
		return 0, fmt.Errorf("产物通道数或采样率与信号坐标不一致")
	}
	if err := VerifySegmentBounds(signal.Segments, record.Shape[1]); err != nil {
		return 0, err
	}
	if channels := goal.Requirements.Channels; len(channels) > 0 && !reflect.DeepEqual(channels, signal.Names) {
		return 0, fmt.Errorf("输出通道或通道顺序与要求不一致")
	}
	if goal.Requirements.FullRecord {
		dropS := baselineDropSeconds(summary.Settings, goal.Requirements.Steps)
		if err := VerifyFullRecordWithBaselineDrop(storage, manifests, goal.SourceID, signal.Segments, dropS); err != nil {
			return 0, err
		}
	}
	if err := VerifySignalFile(storage, record.URI, summary.Checks.SHA256); err != nil {
		return 0, err
	}
	return next, nil
}

func VerifySegmentBounds(segments []map[string]any, samples int) error {
	cursor := float64(0)
	for _, segment := range segments {
		start, startOK := segment["start_sample"].(float64)
		end, endOK := segment["end_sample"].(float64)
		if !startOK || !endOK || start != cursor || end <= start || end != math.Trunc(end) {
			return fmt.Errorf("产物连续段的样本边界缺失、重叠或不连续")
		}
		cursor = end
	}
	if cursor != float64(samples) {
		return fmt.Errorf("产物连续段没有覆盖全部保存样本")
	}
	return nil
}

func VerifySignalFile(storage, path, expectedHash string) error {
	root, err := filepath.EvalSymlinks(filepath.Join(storage, "artifacts"))
	if err != nil {
		return err
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return fmt.Errorf("信号文件不存在或无法读取：%w", err)
	}
	relative, err := filepath.Rel(root, resolved)
	if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return fmt.Errorf("信号文件不在受控产物目录内")
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return fmt.Errorf("信号文件为空、不是普通文件或无法读取")
	}
	file, err := os.Open(resolved)
	if err != nil {
		return err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return err
	}
	if expectedHash == "" || hex.EncodeToString(hash.Sum(nil)) != expectedHash {
		return fmt.Errorf("信号文件内容与实际存盘验收的 SHA-256 不一致或缺失")
	}
	return nil
}

func baselineDropSeconds(actualSteps, requiredSteps []map[string]any) float64 {
	extract := func(steps []map[string]any) (float64, bool) {
		total := 0.0
		found := false
		for _, st := range steps {
			if op, _ := st["op"].(string); op != "remove_baseline" {
				continue
			}
			if drop, ok := st["drop"].(bool); ok && !drop {
				continue
			}
			secs := float64(3)
			if v, ok := st["actual_seconds"].(float64); ok && v > 0 {
				secs = v
			} else if v, ok := st["seconds"].(float64); ok && v > 0 {
				secs = v
			}
			total += secs
			found = true
		}
		return total, found
	}
	if s, ok := extract(actualSteps); ok {
		return s
	}
	if s, ok := extract(requiredSteps); ok {
		return s
	}
	return 0
}

func VerifyFullRecord(storage string, manifests []*contracts.Manifest, source string, segments []map[string]any) error {
	return VerifyFullRecordWithBaselineDrop(storage, manifests, source, segments, 0)
}

func VerifyFullRecordWithBaselineDrop(storage string, manifests []*contracts.Manifest, source string, segments []map[string]any, baselineDropS float64) error {
	var original []map[string]any
	if strings.HasPrefix(source, "art_") {
		record, err := artifacts.Load(storage, source)
		if err != nil {
			return err
		}
		var signal struct {
			Segments []map[string]any `json:"segments"`
		}
		_ = json.Unmarshal(record.Signal, &signal)
		original = signal.Segments
	} else {
		for _, manifest := range manifests {
			if manifest == nil || manifest.ManifestID != source {
				continue
			}
			for _, raw := range manifest.Segments {
				var segment map[string]any
				_ = json.Unmarshal(raw, &segment)
				original = append(original, segment)
			}
			if len(original) == 0 && manifest.DurationS != nil {
				original = []map[string]any{{"original_start_s": float64(0), "original_end_s": *manifest.DurationS}}
			}
		}
	}
	if len(original) == 0 || len(original) != len(segments) {
		return fmt.Errorf("无法确认完整记录覆盖：来源与产物的连续段数量缺失或不同")
	}
	for i, segment := range original {
		for _, field := range []string{"original_start_s", "original_end_s"} {
			value, known := segment[field]
			if !known {
				return fmt.Errorf("完整记录覆盖不匹配：第 %d 段 %s 改变或缺失", i+1, field)
			}
			expected := value
			if field == "original_start_s" && baselineDropS > 0 {
				if f, ok := value.(float64); ok {
					expected = f + baselineDropS
				}
			}
			if !EqualParameter(expected, segments[i][field]) {
				return fmt.Errorf("完整记录覆盖不匹配：第 %d 段 %s 改变或缺失", i+1, field)
			}
		}
	}
	return nil
}

var stageArtifactKinds = map[string]bool{
	"normalized_signal": true,
	"windows":           true,
	"features":          true,
}

// PropagateDAGInvalidation applies causal stale propagation across the artifact provenance DAG:
// 1. Metadata updates replacing oldManifestID -> newManifestID cascade Stale across oldManifestID's entire subgraph.
// 2. Re-running an upstream stage (normalized_signal, windows, features) supersedes older forked branches on the same source.
func PropagateDAGInvalidation(ledger *harness.ExecutionEvidenceLedger, replacedManifests map[string]string, newNodes []*harness.ArtifactNode) {
	if ledger == nil {
		return
	}
	for oldID, newID := range replacedManifests {
		if oldID != "" && newID != "" && oldID != newID {
			ledger.InvalidateManifestSubgraph(oldID, newID, "源记录元数据已修订")
		}
	}
	for _, incoming := range newNodes {
		if incoming == nil || !stageArtifactKinds[incoming.Kind] {
			continue
		}
		saved := ledger.Artifacts[incoming.ArtifactID]
		if saved == nil {
			saved = incoming
		}
		ledger.InvalidateSupersededSiblings(saved, "上游处理参数或分析范围已更新", func(older, newer *harness.ArtifactNode) bool {
			if !stageArtifactKinds[older.Kind] || !sharesCommonManifest(older.InputManifestIDs, newer.InputManifestIDs) {
				return false
			}
			if older.RunSeq < newer.RunSeq {
				// Cross-run parameter revision (e.g. D4 full-range -> 10-30s): a new signal or window stage supersedes older branches.
				if newer.Kind == "normalized_signal" {
					return true
				}
				if newer.Kind == "windows" && (older.Kind == "windows" || older.Kind == "features") {
					return true
				}
				if newer.Kind == "features" && older.Kind == "features" && equalStringSets(older.ParentArtifactIDs, newer.ParentArtifactIDs) {
					return true
				}
				return false
			}
			// Same-run recomputation on the exact same direct inputs (e.g. repairing window length or filter order).
			return older.Kind == newer.Kind && equalStringSets(older.ParentArtifactIDs, newer.ParentArtifactIDs)
		})
	}
}

func sharesCommonManifest(a, b []string) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	set := map[string]bool{}
	for _, x := range a {
		if x != "" {
			set[x] = true
		}
	}
	for _, y := range b {
		if set[y] {
			return true
		}
	}
	return false
}

func equalStringSets(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	set := map[string]int{}
	for _, x := range a {
		set[x]++
	}
	for _, y := range b {
		if set[y] == 0 {
			return false
		}
		set[y]--
	}
	return true
}

// EvaluateDomainStop performs deterministic disk re-verification of preprocessing contracts,
// zero-tool ungrounded derived EEG metric gating, explicit emotion-assessment closure,
// and single-shot unconsumed-windows soft guidance.
func EvaluateDomainStop(
	storage string,
	opts Options,
	runSeq int,
	runStart int,
	totalRunTools int,
	activeSkillName string,
	manifests []*contracts.Manifest,
	sessionArtifacts []json.RawMessage,
	messages []llm.Message,
	candidateAnswer string,
	state *PreprocessDomainState,
	ledger *harness.ExecutionEvidenceLedger,
) harness.StopDecision {
	var dec harness.StopDecision

	// 1. Re-verify established preprocessing artifacts on disk and clear abandoned pre-quote attempts if recovered.
	if state != nil && !opts.DisablePreflightContract {
		_, succeeded, _ := ledger.RunStats(runSeq)
		if len(state.Goals) == 0 && state.UnresolvedError != "" && succeeded > 0 {
			state.UnresolvedError = ""
		}
		if storage != "" {
			for _, goal := range state.Goals {
				if goal == nil || goal.VerifiedArtifact == "" {
					continue
				}
				record, err := artifacts.Load(storage, goal.VerifiedArtifact)
				if err == nil {
					var summary struct {
						Checks struct {
							SHA256 string `json:"sha256"`
						} `json:"saved_signal_checks"`
					}
					_ = json.Unmarshal(record.Summary, &summary)
					err = VerifySignalFile(storage, record.URI, summary.Checks.SHA256)
				}
				if err != nil {
					goal.VerifiedArtifact = ""
					goal.Issues = []string{err.Error()}
				}
			}
		}
		dec.HardViolations = append(dec.HardViolations, state.FormatProblems()...)
	}

	// 2. Zero-tool ungrounded derived signal analysis gate:
	// When EEG manifests exist, zero tools ran in this run, and no prior artifacts/tool outputs exist in the session,
	// block candidate answers that claim derived spectral/windowed/segment-comparison computations with novel floating-point
	// numbers absent from <file_context> and the user prompt (while preserving T01 static header / feasibility refusals).
	if !opts.DisableEvidenceLedger && totalRunTools == 0 && len(sessionArtifacts) == 0 {
		if msg := checkZeroToolDerivedEEGClaims(manifests, messages, candidateAnswer); msg != "" {
			dec.HardViolations = append(dec.HardViolations, msg)
		}
	}

	// 2. Explicit emotion-assessment closure: ONLY when emotion_recognition skill is active
	// or analyze_signal(emotion_review=true) was called, and no neural classifier is compatible.
	if featID := checkMissingExplicitEmotionAssessment(runStart, activeSkillName, manifests, sessionArtifacts, messages); featID != "" {
		dec.HardViolations = append(dec.HardViolations,
			"本次已激活情绪审阅流程并生成特征产物 "+featID+"，但尚未调用 save_emotion_assessment 将情绪评审记录落盘。请立即调用 save_emotion_assessment(features_id=\""+featID+"\", ...) 保存（仅汇报测量用 assessment_status=\"unassessed\"、label=null；给出候选判断用 assessment_status=\"hypothesis\" 并按用户要求传入 labels 与 rationale），保存成功后再给出最终回复。")
	}

	// 3. Soft single-shot reminder when segment_signal produced windows that no downstream tool consumed.
	if !opts.DisableEvidenceLedger && ledger != nil {
		unconsumed := ledger.UnconsumedRunArtifactsByKind(runSeq, "windows", map[string]bool{
			"extract_features": true,
			"analyze_signal":   true,
			"run_python":       true,
			"export":           true,
			"read_artifact":    true,
		})
		if len(unconsumed) > 0 {
			dec.SoftWarnings = append(dec.SoftWarnings,
				"本次调用了 segment_signal 生成窗口索引表（"+strings.Join(unconsumed, "、")+"，仅含窗口坐标不含频谱/特征数值），尚未调用 extract_features 或后续分析工具。若用户请求包含特征计算或统计比较，请继续调用 extract_features；若用户仅要求切窗则可直接说明并交付。")
		}
	}

	return dec
}

func checkMissingExplicitEmotionAssessment(
	runStart int,
	activeSkillName string,
	manifests []*contracts.Manifest,
	sessionArtifacts []json.RawMessage,
	messages []llm.Message,
) string {
	for _, m := range manifests {
		if m == nil {
			continue
		}
		for _, c := range m.Compat {
			if c.Status == "compatible" || c.Status == "mappable" {
				return ""
			}
		}
	}
	explicitEmotionFlow := activeSkillName == "emotion_recognition"
	if !explicitEmotionFlow {
		for i := runStart; i < len(messages); i++ {
			msg := messages[i]
			for _, tc := range msg.ToolCalls {
				if tc.Function.Name == "read_skill" && strings.Contains(tc.Function.Arguments, `"emotion_recognition"`) {
					explicitEmotionFlow = true
				}
				if tc.Function.Name == "analyze_signal" && strings.Contains(strings.ReplaceAll(tc.Function.Arguments, " ", ""), `"emotion_review":true`) {
					explicitEmotionFlow = true
				}
			}
			if msg.Role == "tool" && msg.Name == "read_skill" && strings.Contains(msg.Content, `"emotion_recognition"`) {
				explicitEmotionFlow = true
			}
		}
	}
	if !explicitEmotionFlow {
		return ""
	}
	lastFeatID := ""
	savedAssessment := false
	for i := runStart; i < len(messages); i++ {
		m := messages[i]
		if m.Role != "tool" {
			continue
		}
		if isErr, _, _, _ := harness.ParseErrorPayload(m.Content); isErr {
			continue
		}
		if m.Name == "save_emotion_assessment" {
			savedAssessment = true
		}
		if m.Name == "analyze_signal" {
			if strings.Contains(strings.ReplaceAll(m.Content, " ", ""), `"emotion_review":true`) {
				savedAssessment = true
			} else {
				for j := len(sessionArtifacts) - 1; j >= 0; j-- {
					var rec struct {
						ID   string `json:"artifact_id"`
						Kind string `json:"kind"`
					}
					if json.Unmarshal(sessionArtifacts[j], &rec) == nil && rec.Kind == "features" && rec.ID != "" {
						lastFeatID = rec.ID
						break
					}
				}
			}
		}
		var out struct {
			Artifact struct {
				ID   string `json:"artifact_id"`
				Kind string `json:"kind"`
			} `json:"artifact"`
			Artifacts []struct {
				ID   string `json:"artifact_id"`
				Kind string `json:"kind"`
			} `json:"artifacts"`
		}
		if json.Unmarshal([]byte(m.Content), &out) == nil {
			if out.Artifact.Kind == "emotion_assessment" {
				savedAssessment = true
			}
			if out.Artifact.Kind == "features" && out.Artifact.ID != "" {
				lastFeatID = out.Artifact.ID
			}
			for _, a := range out.Artifacts {
				if a.Kind == "emotion_assessment" {
					savedAssessment = true
				}
				if a.Kind == "features" && a.ID != "" {
					lastFeatID = a.ID
				}
			}
		}
	}
	if savedAssessment {
		return ""
	}
	return lastFeatID
}

var (
	derivedComputationClaimRe = regexp.MustCompile(`(?i)(welch|psd|功率谱|频带功率|相对功率|差分熵|\bde\b|hjorth|相关系数|连接性|connectivity|切窗|分窗|窗口表|前半段|后半段|跨试次|差值|\bdiff\s*[=:：]|beta\s*/\s*alpha|alpha\s*/\s*beta)`)
	feasibilityRefusalRe      = regexp.MustCompile(`(?i)(不可逆滤除|已被滤除|位于阻带|无法恢复|无法提取|无法计算|不可解|通道拓扑未知|位置未知|缺少.{0,12}映射|请先提供|需先确认|filtered out|cannot recover|unknown layout)`)
	signalFileMentionRe       = regexp.MustCompile(`(?i)(?:<file_references>|\b[\w\-./]+\.(?:npy|npz|edf|bdf|gdf|fif|set|vhdr|cnt|mat)\b)`)
	decimalMeasurementRe      = regexp.MustCompile(`[+-]?\b\d+\.\d+\b`)
	standardBandEdgeDecimals  = map[string]bool{
		"0.1": true, "0.5": true, "1.0": true, "2.0": true, "4.0": true, "8.0": true,
		"12.0": true, "13.0": true, "30.0": true, "40.0": true, "45.0": true, "50.0": true, "60.0": true,
		"0.50": true, "4.00": true, "8.00": true, "12.00": true, "13.00": true, "30.00": true, "40.00": true, "45.00": true, "50.00": true, "60.00": true,
	}
)

func checkZeroToolDerivedEEGClaims(manifests []*contracts.Manifest, messages []llm.Message, answer string) string {
	if strings.TrimSpace(answer) == "" {
		return ""
	}
	hasSignalTarget := false
	var staticContext strings.Builder
	for _, m := range manifests {
		if m != nil && m.Modality == "eeg" {
			hasSignalTarget = true
			if b, err := json.Marshal(m); err == nil {
				staticContext.Write(b)
				staticContext.WriteByte('\n')
			}
		}
	}
	// If earlier turns in the session already ran tools, do not flag multi-turn summaries of prior results.
	for _, msg := range messages {
		if msg.Role == "tool" {
			return ""
		}
		if msg.Role == "user" {
			if signalFileMentionRe.MatchString(msg.Content) {
				hasSignalTarget = true
			}
			if !strings.HasPrefix(strings.TrimSpace(msg.Content), "<") {
				staticContext.WriteString(msg.Content)
				staticContext.WriteByte('\n')
			}
		}
	}
	if !hasSignalTarget {
		return ""
	}
	if harness.AdmitsExecutionFailure(answer) || feasibilityRefusalRe.MatchString(answer) {
		return ""
	}
	if !derivedComputationClaimRe.MatchString(answer) {
		return ""
	}
	knownBlob := staticContext.String()
	for _, tok := range decimalMeasurementRe.FindAllString(answer, -1) {
		unsigned := strings.TrimLeft(tok, "+-")
		if standardBandEdgeDecimals[unsigned] {
			continue
		}
		if !strings.Contains(knownBlob, unsigned) {
			return "本会话针对脑电信号文件尚未执行任何计算工具，<file_context> 仅提供静态头信息与初筛指标，不包含分窗频谱、特征比值或分段对比数值（如 " + tok + "）。严禁在未调用工具前心算或编造派生分析数值；请立即调用对应工具（如 inspect_record、preprocess、segment_signal、extract_features 或 run_python）实际执行计算，拿到真实工具返回结果后再回答。"
		}
	}
	return ""
}
