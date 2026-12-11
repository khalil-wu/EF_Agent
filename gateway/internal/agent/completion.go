package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/domain/eeg"
	"eegagent/gateway/internal/harness"
	"eegagent/gateway/internal/llm"
)

// PlanStep is one item of the model-maintained work plan, after Codex's update_plan and Claude Code's TodoWrite.
type PlanStep struct {
	Step   string `json:"step"`
	Status string `json:"status"`
	Note   string `json:"note,omitempty"`
}

const planSchema = `{"type":"object","properties":{"explanation":{"type":"string","description":"一句话说明这次更新的原因，可省略"},"plan":{"type":"array","minItems":1,"maxItems":12,"items":{"type":"object","properties":{"step":{"type":"string","description":"可检查的交付步骤，例如“计算 O1/O2 逐窗 alpha 功率并导出 CSV”"},"status":{"type":"string","enum":["pending","in_progress","completed","blocked","cancelled"]},"note":{"type":"string","description":"blocked 或 cancelled 时必填：原因或缺少的信息"}},"required":["step","status"]}}},"required":["plan"]}`

const planDescription = "维护本次多步任务的工作计划。3 步以上的分析、批量处理或文件交付先列出可检查的步骤，完成一步就更新状态；问答和单步操作不用。同一时间最多一个 in_progress。结束前每一步都应为 completed，无法完成的标为 blocked 或 cancelled 并在 note 写明原因。计划只用于跟踪，完成依据是真实的工具结果和交付文件。"

func planToolSpec() llm.ToolSpec {
	return llm.NewToolSpec("update_plan", planDescription, json.RawMessage(planSchema))
}

var planStatuses = map[string]bool{"pending": true, "in_progress": true, "completed": true, "blocked": true, "cancelled": true}

func parsePlan(args json.RawMessage) ([]PlanStep, error) {
	var input struct {
		Plan []PlanStep `json:"plan"`
	}
	if err := json.Unmarshal(args, &input); err != nil {
		return nil, err
	}
	if len(input.Plan) == 0 || len(input.Plan) > 12 {
		return nil, fmt.Errorf("计划需要 1–12 个步骤")
	}
	active := 0
	for i := range input.Plan {
		step := &input.Plan[i]
		step.Step, step.Note = strings.TrimSpace(step.Step), strings.TrimSpace(step.Note)
		if step.Step == "" {
			return nil, fmt.Errorf("第 %d 步缺少内容", i+1)
		}
		if !planStatuses[step.Status] {
			return nil, fmt.Errorf("第 %d 步状态需要是 pending、in_progress、completed、blocked 或 cancelled", i+1)
		}
		if (step.Status == "blocked" || step.Status == "cancelled") && step.Note == "" {
			return nil, fmt.Errorf("第 %d 步标为 %s 时需要在 note 写明原因", i+1, step.Status)
		}
		if step.Status == "in_progress" {
			active++
		}
	}
	if active > 1 {
		return nil, fmt.Errorf("同一时间最多一个 in_progress 步骤")
	}
	return input.Plan, nil
}

func executePlan(s *Session, args json.RawMessage) (json.RawMessage, bool) {
	steps, err := parsePlan(args)
	if err != nil {
		return errResult("bad_plan", err.Error()), true
	}
	s.Plan, s.planRun = steps, s.runSeq
	result, _ := json.Marshal(map[string]any{"status": "ok", "open_steps": len(openSteps(steps)), "plan": steps})
	return result, false
}

func openSteps(steps []PlanStep) []PlanStep {
	var open []PlanStep
	for _, step := range steps {
		if step.Status == "pending" || step.Status == "in_progress" {
			open = append(open, step)
		}
	}
	return open
}

func (s *Session) currentOpenSteps() []PlanStep {
	if s.planRun == 0 || s.planRun != s.runSeq {
		return nil
	}
	return openSteps(s.Plan)
}

func planContext(s *Session) string {
	open := s.currentOpenSteps()
	if len(open) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n<plan>\n本次 update_plan 计划中尚未完成的步骤：\n")
	for _, step := range s.Plan {
		fmt.Fprintf(&b, "- [%s] %s", step.Status, step.Step)
		if step.Note != "" {
			fmt.Fprintf(&b, "（%s）", step.Note)
		}
		b.WriteString("\n")
	}
	b.WriteString("</plan>")
	return b.String()
}

var (
	referenceID     = regexp.MustCompile(`\b(?:art|sig|k)_[0-9a-f]{6,}[A-Za-z0-9_]*`)
	artifactLink    = regexp.MustCompile(`artifact://([A-Za-z0-9_.-]+)`)
	artifactLinkExt  = regexp.MustCompile(`\.[A-Za-z0-9]{1,8}$`)
	dataFileMention  = regexp.MustCompile(`(?i)(?:[\w./\\-]+\.(?:edf|bdf|set|vhdr|ahdr|fif|npy|npz|mat|dat|csv|tsv|cnt|gdf|eeg|mff|txt)\b|\b(?:sig|art)_[0-9a-f]{6,})`)
	actionTaskIntent = regexp.MustCompile(`(?i)(画|绘制|计算|提取|滤波|预处理|去伪迹|清理|清洗|检查|排查|分析|导出|分段|切窗|重采样|重参考|识别|查找|读取|运行|比较|对比|统计|生成报告|plot|compute|extract|filter|preprocess|clean|inspect|analyz|export|segment|run|check|list)`)
)

func announcesUnexecutedWork(answer string) bool {
	return harness.AnnouncesDeferredAction(answer)
}

func promisesMidRunContinuation(answer string) bool {
	return harness.PromisesNextTurnContinuation(answer)
}

// knownReferences collects every identifier the session has actually seen: records, artifacts, evidence,
// tool results and user messages. A model's own earlier text is not evidence that an identifier exists.
func (s *Session) knownReferences() map[string]bool {
	known := map[string]bool{}
	add := func(text string) {
		for _, id := range referenceID.FindAllString(text, -1) {
			known[id] = true
		}
	}
	for _, manifest := range append(append([]*contracts.Manifest(nil), s.Manifests...), s.StagedManifests...) {
		if manifest != nil {
			known[manifest.ManifestID] = true
		}
	}
	for _, raw := range s.Artifacts {
		add(string(raw))
	}
	if s.Ledger != nil {
		for id := range s.Ledger.Artifacts {
			known[id] = true
		}
	}
	for id := range s.Sources {
		known[id] = true
	}
	for _, raw := range s.Knowledge {
		add(string(raw))
	}
	for _, messages := range [][]llm.Message{s.ArchivedMessages, s.Messages} {
		for _, message := range messages {
			if message.Role == "tool" || (message.Role == "user" && !strings.HasPrefix(message.Content, "<reflection>")) {
				add(message.Content)
			}
		}
	}
	for _, summary := range s.Summaries {
		add(summary)
	}
	return known
}

func (s *Session) unknownReferences(answer string) []string {
	mentioned := referenceID.FindAllString(answer, -1)
	for _, match := range artifactLink.FindAllStringSubmatch(answer, -1) {
		target := match[1]
		base := artifactLinkExt.ReplaceAllString(target, "")
		if !referenceID.MatchString(base) || referenceID.FindString(base) != base {
			mentioned = append(mentioned, target)
		}
	}
	if len(mentioned) == 0 {
		return nil
	}
	known := s.knownReferences()
	seen := map[string]bool{}
	var unknown []string
	for _, id := range mentioned {
		if !known[id] && !seen[id] {
			seen[id] = true
			unknown = append(unknown, id)
		}
	}
	sort.Strings(unknown)
	return unknown
}

func (s *Session) staleReferencedArtifacts(answer string) []string {
	if s.Ledger == nil || len(s.Ledger.Artifacts) == 0 {
		return nil
	}
	seen := map[string]bool{}
	var staleList []string
	for _, id := range referenceID.FindAllString(answer, -1) {
		if !strings.HasPrefix(id, "art_") || seen[id] {
			continue
		}
		if node := s.Ledger.Artifacts[id]; node != nil && node.Stale {
			seen[id] = true
			if node.SupersededBy != "" {
				staleList = append(staleList, fmt.Sprintf("%s（已过时，最新替代产物为 %s）", id, node.SupersededBy))
			} else {
				staleList = append(staleList, id+"（已过时失效）")
			}
		}
	}
	sort.Strings(staleList)
	return staleList
}

// runToolCounts returns (total, succeeded, failed) tool executions recorded since the current run began.
func (s *Session) runToolCounts() (total, succeeded, failed int) {
	if s.Ledger != nil {
		lt, ls, lf := s.Ledger.RunStats(s.runSeq)
		if lt > 0 {
			return lt, ls, lf
		}
	}
	for i := s.runStart; i < len(s.Messages); i++ {
		if s.Messages[i].Role != "tool" {
			continue
		}
		total++
		if isErr, _, _ := parseToolErrorMessage(s.Messages[i].Content); isErr {
			failed++
		} else {
			succeeded++
		}
	}
	return total, succeeded, failed
}

func (s *Session) ranToolThisRun() bool {
	total, _, _ := s.runToolCounts()
	return total > 0
}

func (s *Session) trailingUnrecoveredToolFailure() (bool, string) {
	if s.Ledger != nil {
		if lt, _, _ := s.Ledger.RunStats(s.runSeq); lt > 0 {
			return s.Ledger.TrailingUnrecoveredFailure(s.runSeq)
		}
	}
	for i := len(s.Messages) - 1; i >= s.runStart; i-- {
		m := s.Messages[i]
		if m.Role != "tool" || m.Name == "update_plan" || m.Name == "read_skill" {
			continue
		}
		isErr, code, cat, _ := harness.ParseErrorPayload(m.Content)
		if !isErr {
			return false, ""
		}
		if cat == harness.ErrCatDomainInfeasible {
			return false, ""
		}
		detail := m.Name
		if code != "" {
			detail += " (" + code + ")"
		}
		return true, detail
	}
	return false, ""
}

func (s *Session) sessionEvidencePool() []string {
	var pool []string
	for _, m := range append(append([]*contracts.Manifest(nil), s.Manifests...), s.StagedManifests...) {
		if m != nil {
			if b, err := json.Marshal(m); err == nil {
				pool = append(pool, string(b))
			}
		}
	}
	for _, raw := range s.Artifacts {
		pool = append(pool, string(raw))
	}
	for _, raw := range s.Knowledge {
		pool = append(pool, string(raw))
	}
	for _, raw := range s.KnowledgeFacts {
		pool = append(pool, string(raw))
	}
	for _, raw := range s.Sources {
		pool = append(pool, string(raw))
	}
	for _, sum := range s.Summaries {
		pool = append(pool, sum)
	}
	for _, messages := range [][]llm.Message{s.ArchivedMessages, s.Messages} {
		for _, msg := range messages {
			if msg.Role == "tool" {
				pool = append(pool, msg.Content)
				if len(msg.ToolPresentation) > 0 {
					pool = append(pool, string(msg.ToolPresentation))
				}
			} else if msg.Role == "user" && !strings.HasPrefix(strings.TrimSpace(msg.Content), "<reflection>") {
				pool = append(pool, msg.Content)
			}
		}
	}
	return pool
}

func (s *Session) hasDataContextOrTools(totalTools int) bool {
	if totalTools > 0 || len(s.Manifests) > 0 || len(s.Artifacts) > 0 || s.WorkspaceID != "" {
		return true
	}
	for _, m := range s.Messages {
		if m.Role == "user" && strings.Contains(m.Content, "<file_references>") {
			return true
		}
	}
	return false
}

// hasActiveTaskTarget reports whether the latest user message in this run names a data file/ID or an executable analysis intent.
func (s *Session) hasActiveTaskTarget() bool {
	for i := len(s.Messages) - 1; i >= s.runStart && i >= 0; i-- {
		m := s.Messages[i]
		if m.Role != "user" {
			continue
		}
		trimmed := strings.TrimSpace(m.Content)
		if strings.HasPrefix(trimmed, "<reflection>") ||
			strings.HasPrefix(trimmed, "<compaction_summary>") ||
			strings.HasPrefix(trimmed, "<file_context>") ||
			strings.HasPrefix(trimmed, "<latest_context>") ||
			strings.HasPrefix(trimmed, "<generation_limit>") {
			continue
		}
		return dataFileMention.MatchString(trimmed) || actionTaskIntent.MatchString(trimmed)
	}
	return false
}

func (s *Session) unverifiedDeliveryFiles(answer string) []string {
	var knownPaths []string
	knownPaths = append(knownPaths, s.ScratchFiles...)
	for _, m := range append(append([]*contracts.Manifest(nil), s.Manifests...), s.StagedManifests...) {
		if m == nil {
			continue
		}
		if m.OriginalName != "" {
			knownPaths = append(knownPaths, m.OriginalName)
		}
		if m.SourcePath != "" {
			knownPaths = append(knownPaths, m.SourcePath)
		}
		knownPaths = append(knownPaths, m.SourceFiles...)
	}
	for _, raw := range s.Artifacts {
		var rec struct {
			URI             string `json:"uri"`
			Representations map[string]struct {
				URI string `json:"uri"`
			} `json:"representations"`
		}
		if json.Unmarshal(raw, &rec) == nil {
			if rec.URI != "" {
				knownPaths = append(knownPaths, rec.URI)
			}
			for _, rep := range rec.Representations {
				if rep.URI != "" {
					knownPaths = append(knownPaths, rep.URI)
				}
			}
		}
	}
	if s.Ledger != nil {
		for _, node := range s.Ledger.Artifacts {
			if node != nil && node.URI != "" {
				knownPaths = append(knownPaths, node.URI)
			}
		}
		for _, r := range s.Ledger.Records {
			knownPaths = append(knownPaths, r.Lineage.WorkspaceWrites...)
			for _, cf := range r.Integrity.CheckedFiles {
				if cf.Path != "" {
					knownPaths = append(knownPaths, cf.Path)
				}
			}
		}
	}
	var haystacks []string
	for _, messages := range [][]llm.Message{s.ArchivedMessages, s.Messages} {
		for _, msg := range messages {
			if msg.Role == "tool" || (msg.Role == "user" && !strings.HasPrefix(strings.TrimSpace(msg.Content), "<reflection>")) {
				haystacks = append(haystacks, msg.Content)
				if len(msg.ToolPresentation) > 0 {
					haystacks = append(haystacks, string(msg.ToolPresentation))
				}
			}
		}
	}
	return harness.UnverifiedDeliveryFiles(answer, knownPaths, haystacks)
}

// corruptedRunArtifacts inspects both the ExecutionEvidenceLedger and transcript tool summaries
// for active (non-stale) outputs produced in this run that violate AllFinite, EmptyPayload, or NullNumericCount == 0.
func (s *Session) corruptedRunArtifacts() []string {
	byID := map[string]string{}
	formatPaths := func(id string, paths []string) string {
		if len(paths) == 0 {
			return id
		}
		if len(paths) > 5 {
			paths = paths[:5]
		}
		return id + "（非有限值位置: " + strings.Join(paths, ", ") + "）"
	}
	if s.Ledger != nil {
		for _, entry := range s.Ledger.CorruptedActiveRunOutputs(s.runSeq) {
			key := entry
			if idx := strings.Index(entry, "（"); idx > 0 {
				key = entry[:idx]
			}
			byID[key] = entry
		}
	}
	fullByID := map[string]json.RawMessage{}
	for _, raw := range s.Artifacts {
		var meta struct {
			ID string `json:"artifact_id"`
		}
		if json.Unmarshal(raw, &meta) == nil && meta.ID != "" {
			fullByID[meta.ID] = raw
		}
	}
	inspectSummary := func(raw json.RawMessage) (bool, []string) {
		var sum struct {
			SavedChecks *struct {
				Finite *bool `json:"finite"`
			} `json:"saved_signal_checks"`
			Inspection *struct {
				Finite           *bool    `json:"finite"`
				EmptyFile        bool     `json:"empty_file"`
				EmptyPayload     bool     `json:"empty_payload"`
				NullNumericCount int      `json:"null_numeric_count"`
				HasNullNumerics  bool     `json:"has_null_numerics"`
				NonFinitePaths   []string `json:"non_finite_paths"`
			} `json:"inspection"`
			Integrity *struct {
				Finite           *bool    `json:"finite"`
				AllFinite        *bool    `json:"all_finite"`
				EmptyPayload     bool     `json:"empty_payload"`
				NullNumericCount int      `json:"null_numeric_count"`
				NonFinitePaths   []string `json:"non_finite_paths"`
			} `json:"integrity"`
		}
		if json.Unmarshal(raw, &sum) != nil {
			return false, nil
		}
		var paths []string
		if sum.Inspection != nil && len(sum.Inspection.NonFinitePaths) > 0 {
			paths = sum.Inspection.NonFinitePaths
		} else if sum.Integrity != nil && len(sum.Integrity.NonFinitePaths) > 0 {
			paths = sum.Integrity.NonFinitePaths
		}
		if sum.SavedChecks != nil && sum.SavedChecks.Finite != nil && !*sum.SavedChecks.Finite {
			return true, paths
		}
		if sum.Inspection != nil && ((sum.Inspection.Finite != nil && !*sum.Inspection.Finite) ||
			sum.Inspection.EmptyFile || sum.Inspection.EmptyPayload ||
			sum.Inspection.NullNumericCount > 0 || sum.Inspection.HasNullNumerics) {
			return true, paths
		}
		if sum.Integrity != nil && ((sum.Integrity.AllFinite != nil && !*sum.Integrity.AllFinite) ||
			(sum.Integrity.Finite != nil && !*sum.Integrity.Finite) ||
			sum.Integrity.EmptyPayload || sum.Integrity.NullNumericCount > 0) {
			return true, paths
		}
		return false, nil
	}
	for i := s.runStart; i < len(s.Messages); i++ {
		if s.Messages[i].Role != "tool" {
			continue
		}
		var out struct {
			Summary   json.RawMessage   `json:"summary"`
			Artifact  json.RawMessage   `json:"artifact"`
			Artifacts []json.RawMessage `json:"artifacts"`
		}
		if json.Unmarshal([]byte(s.Messages[i].Content), &out) != nil {
			continue
		}
		items := out.Artifacts
		if len(out.Artifact) > 2 {
			items = append([]json.RawMessage{out.Artifact}, items...)
		}
		for _, raw := range items {
			var rec struct {
				ID      string          `json:"artifact_id"`
				Summary json.RawMessage `json:"summary"`
			}
			if json.Unmarshal(raw, &rec) != nil || rec.ID == "" {
				continue
			}
			if existing, seen := byID[rec.ID]; seen && strings.Contains(existing, "非有限值位置") {
				continue
			}
			if s.Ledger != nil {
				if node := s.Ledger.Artifacts[rec.ID]; node != nil && node.Stale {
					continue
				}
			}
			corrupted, paths := inspectSummary(rec.Summary)
			if !corrupted && len(out.Artifact) > 2 && len(out.Artifacts) == 0 {
				corrupted, paths = inspectSummary(out.Summary)
			}
			if (!corrupted || len(paths) == 0) && len(fullByID[rec.ID]) > 2 {
				var full struct {
					Summary json.RawMessage `json:"summary"`
				}
				if json.Unmarshal(fullByID[rec.ID], &full) == nil {
					fc, fp := inspectSummary(full.Summary)
					corrupted = corrupted || fc
					if len(paths) == 0 {
						paths = fp
					}
				}
			}
			if corrupted {
				byID[rec.ID] = formatPaths(rec.ID, paths)
			}
		}
	}
	if len(byID) == 0 {
		return nil
	}
	broken := make([]string, 0, len(byID))
	for _, desc := range byID {
		broken = append(broken, desc)
	}
	sort.Strings(broken)
	return broken
}

// CompletionCheck uses the default full EEG governance configuration.
func CompletionCheck(maxRounds int) func(context.Context, *Session, string) (bool, string) {
	return CompletionCheckWithOptions("", maxRounds, eeg.Options{})
}

// CompletionCheckWithOptions runs stratified deterministic BeforeStop verification via StopGuardFSM:
// - Tier 1 HardViolations (preprocessing contract, unknown/stale references, active corrupted payloads regardless of
//   whether their IDs are mentioned in prose, all-tools-failed fabrication, explicit emotion assessment closure):
//   if unresolved when stop-block budget is exhausted, returns VerdictFailUnresolved and aborts with CompletionFailure.
// - Tier 2 SoftWarnings (open update_plan steps, unexecuted deferred promises, unconsumed windows):
//   fires at most once (!StopHookActive) and unconditionally allows stop on re-entry.
func CompletionCheckWithOptions(storage string, maxRounds int, opts eeg.Options) func(context.Context, *Session, string) (bool, string) {
	return func(ctx context.Context, s *Session, answer string) (bool, string) {
		if ctx.Err() != nil || s.PendingInput != nil || opts.DisableCompletionCheck {
			return false, ""
		}
		s.StopState.MaxTotalStopBlocks = maxRounds
		if s.StopState.MaxNoToolBlocks <= 0 {
			s.StopState.MaxNoToolBlocks = harness.DefaultMaxNoToolBlocks
		}

		var decision harness.StopDecision
		totalTools, succeededTools, failedTools := s.runToolCounts()

		// Domain-level Tier 1 & Tier 2 checks.
		activeSkill := ""
		if s.ActiveSkill != nil {
			activeSkill = s.ActiveSkill.Name
		}
		prepState := s.LoadPreprocessDomainState()
		domDec := eeg.EvaluateDomainStop(
			storage,
			opts,
			s.runSeq,
			s.runStart,
			totalTools,
			activeSkill,
			s.Manifests,
			s.Artifacts,
			s.Messages,
			answer,
			prepState,
			s.Ledger,
		)
		s.SavePreprocessDomainState(prepState)
		decision.HardViolations = append(decision.HardViolations, domDec.HardViolations...)
		decision.SoftWarnings = append(decision.SoftWarnings, domDec.SoftWarnings...)

		// Tier 1.1: Unknown fabricated IDs / placeholder artifact:// links.
		if unknown := s.unknownReferences(answer); len(unknown) > 0 {
			if !s.ranToolThisRun() {
				decision.HardViolations = append(decision.HardViolations,
					"回复引用了本会话中不存在的编号："+strings.Join(unknown, "、")+"，且本次请求尚未调用任何工具。绝不能把不存在的编号换成另一个编造编号；请立即调用对应工具生成真实产物后再引用其返回的 artifact_id。")
			} else {
				decision.HardViolations = append(decision.HardViolations,
					"回复引用了本会话中不存在的编号："+strings.Join(unknown, "、")+"。只使用工具结果或 latest_context 中出现过的真实 artifact_id、manifest_id 和引用编号，改正后重新给出最终回复。")
			}
		}

		// Tier 1.2: Stale artifact references superseded by newer parameter/range runs.
		if !opts.DisableDAGInvalidation {
			if staleRefs := s.staleReferencedArtifacts(answer); len(staleRefs) > 0 {
				decision.HardViolations = append(decision.HardViolations,
					"回复引用了已被上游重算覆盖的过时产物："+strings.Join(staleRefs, "、")+"。请改用最新生成的有效产物数据与编号重新组织最终回复。")
			}
		}

		// Tier 1.3: Active corrupted outputs in this run (AllFinite == false, EmptyPayload, or NullNumericCount > 0),
		// enforced regardless of whether the candidate prose mentions the artifact_id.
		if !opts.DisableEvidenceLedger {
			if broken := s.corruptedRunArtifacts(); len(broken) > 0 {
				decision.HardViolations = append(decision.HardViolations,
					"本轮生成的活跃交付产物或文件包含 NaN/Inf/空值（null）或为空文件："+strings.Join(broken, "、")+"。严禁交付含非有限值或空载荷的计算结果；请检查计算逻辑（如滤波发散、除零、空切片或坏窗）并重新生成全部有限的有效产物后再回答。")
			}
		}

		// Tier 1.4: All executed tools failed, OR trailing tool execution failed without recovery, without acknowledging failure.
		if failedTools > 0 && succeededTools == 0 && !harness.AdmitsExecutionFailure(answer) {
			decision.HardViolations = append(decision.HardViolations,
				"本次调用的工具全部执行失败（尚无任何一次工具成功返回真实结果），严禁在未成功运行的情况下输出未经证实的计算结论。请依据报错修正参数/代码（单记录选通道特征优先改用内置 segment_signal + extract_features(channels=...) + export(\"csv\")）重新执行并拿到成功结果，或明确如实说明执行失败原因。")
		} else if !opts.DisableEvidenceLedger && !harness.AdmitsExecutionFailure(answer) {
			if unrecovered, lastFail := s.trailingUnrecoveredToolFailure(); unrecovered {
				decision.HardViolations = append(decision.HardViolations,
					"本轮最后一次工具调用（"+lastFail+"）执行失败且尚未通过后续调用恢复，严禁在后续步骤报错后直接编造计算数值或声称已完成。请立即修正报错重新调用工具（单记录选通道逐窗特征提取请优先改用内置 extract_features(windows_id=..., channels=[...]) + export(\"csv\")，无需手写解析脚本），拿到真实成功结果后再回答；若确实无法完成请如实说明报错原因。")
			}
		}

		// Tier 2.3: Zero-tool announced / self-staged work plan without emitting tool_calls.
		// Gated on real data context or explicit data targets and kept as a SoftWarning (1x max)
		// so empty-session greetings, general Q&A, and wait-on-user replies are never forced into blind tool calls.
		if totalTools == 0 && !harness.AdmitsExecutionFailure(answer) &&
			(s.hasDataContextOrTools(totalTools) || s.hasActiveTaskTarget()) &&
			announcesUnexecutedWork(answer) {
			decision.SoftWarnings = append(decision.SoftWarnings,
				"回复列出了工作计划或宣布了要执行的分析步骤，但本次请求尚未调用任何工具（未发出 tool_calls），结果与图表产物都还不存在。请立即在同一轮发出实际工具调用执行计算，切勿只写计划或自演结果；若因缺少前置条件无法执行或在等待用户提供数据，请直接说明原因。")
		}

		// Tier 1.6: Delivery file existence gate (.csv/.tsv/.json/.npy/.npz/.png/.edf must exist in session outputs/inputs).
		if !opts.DisableEvidenceLedger && !harness.AdmitsExecutionFailure(answer) {
			if missingFiles := s.unverifiedDeliveryFiles(answer); len(missingFiles) > 0 {
				if len(missingFiles) > 6 {
					missingFiles = missingFiles[:6]
				}
				var existing []string
				if s.Ledger != nil {
					for id, node := range s.Ledger.Artifacts {
						if node != nil && node.RunSeq == s.runSeq && !node.Stale {
							label := id
							if node.Kind != "" {
								label += "(" + node.Kind + ")"
							}
							existing = append(existing, label)
						}
					}
					sort.Strings(existing)
					if len(existing) > 5 {
						existing = existing[:5]
					}
				}
				hint := "回复引用或声称生成了本会话中不存在的文件：" + strings.Join(missingFiles, "、") + "。严禁在未落盘的情况下编造输出文件名；请立即调用 export(kind=\"csv\"/\"json\", source_id=...)、save_to_workspace、write_file 或 run_python 实际生成文件，或改用本会话真实产物编号/路径作答。"
				if len(existing) > 0 {
					hint += "本轮已存在的真实产物：" + strings.Join(existing, "、") + "。"
				}
				decision.HardViolations = append(decision.HardViolations, hint)
			}
		}

		// Tier 1.7: Numerical provenance gate (flag >= 2 ungrounded decimal numbers when data context or tools exist).
		if !opts.DisableEvidenceLedger && !harness.AdmitsExecutionFailure(answer) && s.hasDataContextOrTools(totalTools) {
			ungrounded := harness.UngroundedNumbers(answer, s.sessionEvidencePool())
			if len(ungrounded) >= 2 {
				shown := ungrounded
				if len(shown) > 6 {
					shown = shown[:6]
				}
				decision.HardViolations = append(decision.HardViolations,
					"回复包含未在任何工具输出或输入记录中找到依据的数值："+strings.Join(shown, "、")+"。严禁跳过特征提取/脚本工具编造数值或对多通道数组心算浮点除法；请立即调用对应工具（如 extract_features 或在 run_python 中计算并 print 出精确数值）后再基于真实输出作答。")
			}
		}

		// Tier 2.1: Open update_plan steps (soft reminder, 1x max so completed analyses aren't aborted over unchecked todo items).
		if open := s.currentOpenSteps(); len(open) > 0 {
			names := make([]string, len(open))
			for i, step := range open {
				names[i] = fmt.Sprintf("%s（%s）", step.Step, step.Status)
			}
			decision.SoftWarnings = append(decision.SoftWarnings,
				"本次 update_plan 中仍有未关闭的步骤："+strings.Join(names, "；")+"。继续执行这些步骤直到交付；已完成或无法完成的步骤用 update_plan 更新为 completed / blocked / cancelled，然后再给最终回复。")
		}

		// Tier 2.2: Mid-run drop-off continuation promise after some tools already ran.
		if totalTools > 0 && promisesMidRunContinuation(answer) {
			decision.SoftWarnings = append(decision.SoftWarnings,
				"回复承诺“请稍候/下一轮继续执行修正”，但未发出任何 tool_calls，不调用工具本轮就会直接终止。请立即在本轮发出工具调用完成修正与计算，拿到全部真实结果后再输出最终回答。")
		}

		verdict, feedback := harness.EvaluateStop(&s.StopState, s.toolsSinceStopBlock > 0, decision)
		s.completionChecks = s.StopState.TotalStopBlocks
		switch verdict {
		case harness.VerdictBlockContinue:
			return true, feedback
		case harness.VerdictFailUnresolved:
			s.CompletionFailure = feedback
			return false, ""
		default:
			return false, ""
		}
	}
}
