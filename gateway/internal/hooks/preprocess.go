package hooks

import (
	"context"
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
	"sort"
	"strings"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/artifacts"
)

type preprocessCall struct {
	SourceID     string                        `json:"source_id"`
	Steps        []map[string]any              `json:"steps"`
	Requirements *agent.PreprocessRequirements `json:"requirements"`
}

var preprocessFields = map[string]map[string]bool{
	"pick_eeg":        {},
	"pick_channels":   {"channels": true},
	"rereference":     {"method": true, "channel": true},
	"notch":           {"freq": true, "q": true, "phase": true},
	"bandpass":        {"low": true, "high": true, "method": true, "order": true, "phase": true},
	"resample":        {"target_hz": true},
	"remove_baseline": {"seconds": true, "drop": true},
	"normalize":       {"method": true},
}

var preprocessManifestID = regexp.MustCompile(`^sig_[0-9a-f]{6,}$`)

func checkPreprocessSource(storage string, s *agent.Session, call agent.ToolCall) string {
	if call.Name != "preprocess" || s.PreprocessRequest == "" {
		return ""
	}
	var args preprocessCall
	_ = json.Unmarshal(call.Args, &args)
	if preprocessingGoal(s, args.SourceID) != nil {
		return ""
	}
	for _, manifest := range s.Manifests {
		if manifest.ManifestID == args.SourceID && manifest.Modality != "video" && manifest.Modality != "image" {
			return ""
		}
	}
	if preprocessManifestID.MatchString(args.SourceID) {
		if _, err := os.Stat(filepath.Join(storage, "manifests", args.SourceID+".json")); err == nil {
			return ""
		}
	}
	if record, err := artifacts.Load(storage, args.SourceID); err == nil && record.Kind == "normalized_signal" {
		return ""
	}
	reason := "preprocess 来源未登记或不是信号；使用 inspect_record/上传结果中的 manifest_id 或 normalized_signal artifact_id"
	if len(s.Preprocessing) == 0 {
		// An invalid identifier must be repairable without leaving a phantom source goal behind.
		s.Preprocessing = []*agent.PreprocessState{{Lineage: map[string]int{}, Issues: []string{reason}}}
	}
	return reason
}

func beforePreprocess(s *agent.Session, call agent.ToolCall) (bool, string) {
	// Direct worker clients and old snapshots without a current request remain compatible.
	if call.Name != "preprocess" || s.PreprocessRequest == "" {
		return false, ""
	}
	var args preprocessCall
	if err := json.Unmarshal(call.Args, &args); err != nil || args.SourceID == "" || len(args.Steps) == 0 {
		return true, "preprocess 需要 source_id 和非空 steps"
	}
	goal := preprocessingGoal(s, args.SourceID)
	if goal == nil {
		for _, pending := range s.Preprocessing {
			if pending.SourceID == "" {
				goal = pending
				break
			}
		}
		if goal == nil {
			goal = &agent.PreprocessState{}
			s.Preprocessing = append(s.Preprocessing, goal)
		}
		goal.SourceID, goal.Lineage = args.SourceID, map[string]int{args.SourceID: 0}
	}
	if goal.Requirements.Quote == "" {
		if args.Requirements == nil {
			goal.Issues = []string{"首次调用缺少用户约束 requirements，尚未执行"}
			return true, "首次 preprocess 请同时填写 requirements：quote 原样摘录当前用户要求，steps 只记录明确要求，exact_steps 表示是否指定完整顺序。它是本次任务的固定约束，不是把拟调用参数抄成要求。"
		}
		if reason := validateRequirements(s.PreprocessRequest, args.Requirements); reason != "" {
			return true, reason
		}
		goal.Requirements = *args.Requirements
	} else if args.Requirements != nil && !reflect.DeepEqual(*args.Requirements, goal.Requirements) {
		return true, "本次用户的预处理约束已保存，错误恢复不能改写 requirements；修正调用参数而不是降低要求。只有新用户请求才能建立新约束。"
	}
	start, known := goal.Lineage[args.SourceID]
	if !known {
		return true, fmt.Sprintf("处理来源不匹配：本次要求的来源为 %s；只能从该来源或其已核验的中间产物继续", goal.SourceID)
	}
	if _, err := advanceRequirements(goal, start, args.Steps, false); err != nil {
		goal.Issues = []string{err.Error()}
		return true, err.Error() + "；请保留用户要求，修正 preprocess 参数后重试。"
	}
	return false, ""
}

func preprocessingGoal(s *agent.Session, source string) *agent.PreprocessState {
	for _, goal := range s.Preprocessing {
		if _, known := goal.Lineage[source]; known {
			return goal
		}
	}
	return nil
}

func validateRequirements(request string, req *agent.PreprocessRequirements) string {
	if strings.TrimSpace(req.Quote) == "" || !strings.Contains(request, req.Quote) {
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

func advanceRequirements(goal *agent.PreprocessState, start int, steps []map[string]any, effective bool) (int, error) {
	required := goal.Requirements.Steps
	next := start
	for _, step := range steps {
		op, _ := step["op"].(string)
		if next < len(required) && required[next]["op"] == op {
			if err := compareStep(required[next], step, effective); err != nil {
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

func compareStep(expected, actual map[string]any, effective bool) error {
	op, _ := expected["op"].(string)
	for key, want := range expected {
		got, present := stepValue(actual, key, effective)
		if key == "method" {
			want, got = canonicalMethod(op, want), canonicalMethod(op, got)
		}
		if !present || !equalParameter(want, got) {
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
		aliases := map[string]string{"freq": "freq_hz", "low": "low_hz", "high": "high_hz", "target_hz": "output_sample_rate_hz", "seconds": "actual_seconds"}
		if alias := aliases[key]; alias != "" {
			value, ok := step[alias]
			return value, ok
		}
	}
	if value, exists := step[key]; exists {
		return value, true
	}
	if effective {
		// Missing effective parameters are not evidence of a successful operation.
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

func equalParameter(want, got any) bool {
	if a, ok := want.(float64); ok {
		b, numeric := got.(float64)
		return numeric && math.Abs(a-b) <= 1e-9*math.Max(1, math.Abs(a))
	}
	return reflect.DeepEqual(want, got)
}

func afterPreprocess(storage string, s *agent.Session, call agent.ToolCall, result json.RawMessage, failed bool) (json.RawMessage, bool) {
	if call.Name != "preprocess" {
		return result, failed
	}
	var args preprocessCall
	_ = json.Unmarshal(call.Args, &args)
	goal := preprocessingGoal(s, args.SourceID)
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
	next, err := verifyPreprocessArtifact(storage, s, goal, args, out.Artifact.ID)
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
		"status": status, "completed_required_steps": next,
		"required_steps": len(goal.Requirements.Steps), "issues": goal.Issues,
		"preserved_requirements": goal.Requirements,
	}
	if err != nil {
		fields["status"] = "error"
		fields["error"] = map[string]any{"code": "preprocess_contract_mismatch", "message": err.Error(), "recoverable": true}
	}
	body, _ := json.Marshal(fields)
	return body, err != nil
}

func verifyPreprocessArtifact(storage string, s *agent.Session, goal *agent.PreprocessState, args preprocessCall, id string) (int, error) {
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
		if err := compareStep(step, summary.Settings[i], true); err != nil {
			return 0, err
		}
	}
	next, err := advanceRequirements(goal, start, summary.Settings, true)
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
	if err := verifySegmentBounds(signal.Segments, record.Shape[1]); err != nil {
		return 0, err
	}
	if channels := goal.Requirements.Channels; len(channels) > 0 && !reflect.DeepEqual(channels, signal.Names) {
		return 0, fmt.Errorf("输出通道或通道顺序与要求不一致")
	}
	if goal.Requirements.FullRecord {
		if err := verifyFullRecord(storage, s, goal.SourceID, signal.Segments); err != nil {
			return 0, err
		}
	}
	if err := verifySignalFile(storage, record.URI, summary.Checks.SHA256); err != nil {
		return 0, err
	}
	return next, nil
}

func verifySegmentBounds(segments []map[string]any, samples int) error {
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

func verifySignalFile(storage, path, expectedHash string) error {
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

func verifyFullRecord(storage string, s *agent.Session, source string, segments []map[string]any) error {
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
		for _, manifest := range s.Manifests {
			if manifest.ManifestID != source {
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
			if !known || !equalParameter(value, segments[i][field]) {
				return fmt.Errorf("完整记录覆盖不匹配：第 %d 段 %s 改变或缺失", i+1, field)
			}
		}
	}
	return nil
}

var preprocessIntentRe = regexp.MustCompile(`(?i)(预处理|滤波|带通|高通|低通|陷波|重采样|重参考|去基线|归一化|保留.{0,12}通道|选.{0,6}通道|preprocess|bandpass|notch|filter|resample|rereference|normalize|baseline)`)

// clearAbandonedExploratoryPreprocessGoals drops an unestablished preprocess state (Quote=="") when the user
// never asked for preprocessing and the agent already recovered by completing analysis via other tools.
func clearAbandonedExploratoryPreprocessGoals(s *agent.Session) {
	if len(s.Preprocessing) == 0 || preprocessIntentRe.MatchString(s.PreprocessRequest) {
		return
	}
	recovered := false
	for _, m := range s.Messages {
		if m.Role == "tool" && (m.Name == "run_python" || m.Name == "analyze_signal" || m.Name == "plot" || m.Name == "extract_features") {
			if strings.Contains(m.Content, `"status":"ok"`) || strings.Contains(m.Content, `"status": "ok"`) {
				recovered = true
				break
			}
		}
	}
	if !recovered {
		return
	}
	kept := s.Preprocessing[:0]
	for _, goal := range s.Preprocessing {
		if goal.Requirements.Quote != "" || goal.VerifiedArtifact != "" {
			kept = append(kept, goal)
		}
	}
	s.Preprocessing = kept
}

// Recheck disk state before final delivery, including after a resumed run.
func PreprocessingCompletionCheck(storage string, rounds int) func(context.Context, *agent.Session, string) (bool, string) {
	base := agent.CompletionCheck(rounds)
	return func(ctx context.Context, s *agent.Session, answer string) (bool, string) {
		clearAbandonedExploratoryPreprocessGoals(s)
		for _, goal := range s.Preprocessing {
			if goal.VerifiedArtifact == "" {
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
				err = verifySignalFile(storage, record.URI, summary.Checks.SHA256)
			}
			if err != nil {
				goal.VerifiedArtifact, goal.Issues = "", []string{err.Error()}
			}
		}
		return base(ctx, s, answer)
	}
}
