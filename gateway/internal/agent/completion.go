package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"

	"eegagent/gateway/internal/contracts"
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

// currentOpenSteps only considers a plan written during this run, so an earlier request cannot hold a new one open.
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

var referenceID = regexp.MustCompile(`\b(?:art|sig|k)_[0-9a-f]{6,}[A-Za-z0-9_]*`)

// artifactLink captures every artifact:// target, including placeholders such as art_... that are not IDs at all.
var artifactLink = regexp.MustCompile(`artifact://([^)\s\]"'>]+)`)
var artifactLinkExt = regexp.MustCompile(`\.[A-Za-z0-9]{1,8}$`)

// deferredWork matches a reply that announces an immediate analysis step it has not performed, e.g. "我先绘制功率谱".
var deferredWork = regexp.MustCompile(`(?i)(我先|我将|我会|我准备|接下来我|下面我|现在我|我来|将对|先对|let me|first,? i'll|i will)[^。.\n]{0,40}(绘制|画|计算|处理|生成|执行|检查|读取|运行|分析|导出|分段|提取|比较|plot|compute|calculat|run|process|generat)`)

// conditionalClause marks a plan that waits on the user ("收到映射后，我将…"), which is not unexecuted work.
var conditionalClause = regexp.MustCompile(`(?i)(后|如果|若|一旦|待|如需|if |once |after |when )`)

// fabricatedPastWork matches zero-tool answers that falsely claim signal processing, plotting, or artifact saving already succeeded.
var fabricatedPastWork = regexp.MustCompile(`(?i)((已完成|已按.{0,16}完成|已执行|已对.{0,20}完成|已进行)[^。.\n]{0,48}(预处理|带通|滤波|陷波|重采样|重参考|归一化|切窗|切片|特征|功率谱|绘图|保存|导出|处理)|(已绘制|已画|已计算|已重新计算|已按.{0,24}重新计算|已提取|已切片|已按.{0,16}切片|已分段|已滤波|已重采样|已生成|已保存|已导出|已登记)[^。.\n]{0,48}(波形|功率谱|PSD|图|频带|功率|特征|窗口|信号|产物|CSV|文件|数据)|(处理后的信号|输出信号|信号|产物|结果|图表|文件)[^。.\n]{0,18}(已保存|已生成|已导出|已登记)|\b(?:art|sig)_(?:\.\.\.|…|[a-z]{3,}[a-z0-9_]*))`)

// featureClaimRe matches answers claiming computed numerical EEG features after only calling segment_signal (which produces no features).
var featureClaimRe = regexp.MustCompile(`(?i)(特征已计算|特征提取已完成|提取了[^。.\n]{0,20}(频带功率|差分熵|Hjorth|谱熵)|(α|alpha|beta|theta|delta|gamma)\s*功率[^。.\n]{0,30}(µV|uV|\d+\.\d+)|\|\s*(Fp1|Fp2|C3|C4|O1|O2)\s*\|\s*\d+\.\d+|额叶\s*alpha\s*不对称性\s*\(FAA\))`)

func claimsUnverifiedExecution(answer string) bool {
	return fabricatedPastWork.MatchString(answer)
}

func (s *Session) ranSegmentWithoutFeatures() bool {
	segmented := false
	for i := s.runStart; i < len(s.Messages); i++ {
		m := s.Messages[i]
		if m.Role != "tool" {
			continue
		}
		switch m.Name {
		case "segment_signal":
			if failed, _, _ := parseToolErrorMessage(m.Content); !failed {
				segmented = true
			}
		case "extract_features", "analyze_signal", "run_python":
			if failed, _, _ := parseToolErrorMessage(m.Content); !failed {
				segmented = false
			}
		}
	}
	return segmented
}

var emotionReviewRequestRe = regexp.MustCompile(`(?i)(情绪|效价|唤醒|emotion|valence|arousal)`)
var emotionKnowledgeQuestionRe = regexp.MustCompile(`(?i)(什么是|是什么|区别|原理|能不能喂给|之间是什么关系|what is|difference between)`)

func (s *Session) missingEmotionAssessmentFeatureID() string {
	var userText string
	for i := len(s.Messages) - 1; i >= s.runStart; i-- {
		m := s.Messages[i]
		if m.Role == "user" && !strings.HasPrefix(strings.TrimSpace(m.Content), "<") {
			userText = m.Content
			break
		}
	}
	if userText == "" || !emotionReviewRequestRe.MatchString(userText) || emotionKnowledgeQuestionRe.MatchString(userText) {
		return ""
	}
	for _, m := range s.Manifests {
		for _, c := range m.Compat {
			if c.Status == "compatible" || c.Status == "mappable" {
				return ""
			}
		}
	}
	lastFeatID := ""
	savedAssessment := false
	for i := s.runStart; i < len(s.Messages); i++ {
		m := s.Messages[i]
		if m.Role != "tool" {
			continue
		}
		if failed, _, _ := parseToolErrorMessage(m.Content); failed {
			continue
		}
		if m.Name == "save_emotion_assessment" {
			savedAssessment = true
		}
		if m.Name == "analyze_signal" {
			if strings.Contains(strings.ReplaceAll(m.Content, " ", ""), `"emotion_review":true`) {
				savedAssessment = true
			} else {
				for j := len(s.Artifacts) - 1; j >= 0; j-- {
					var rec struct {
						ID   string `json:"artifact_id"`
						Kind string `json:"kind"`
					}
					if json.Unmarshal(s.Artifacts[j], &rec) == nil && rec.Kind == "features" && rec.ID != "" {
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

func (s *Session) referencesKnownArtifact(answer string) bool {
	known := s.knownReferences()
	for _, id := range referenceID.FindAllString(answer, -1) {
		if strings.HasPrefix(id, "art_") && known[id] {
			return true
		}
	}
	return false
}

func announcesUnexecutedWork(answer string) bool {
	for _, match := range deferredWork.FindAllStringIndex(answer, -1) {
		start := strings.LastIndexAny(answer[:match[0]], "。.\n!?！？") + 1
		if !conditionalClause.MatchString(answer[start:match[1]]) {
			return true
		}
	}
	return false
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
	for id := range s.Sources {
		known[id] = true
	}
	for _, raw := range s.Knowledge {
		add(string(raw))
	}
	for _, messages := range [][]llm.Message{s.ArchivedMessages, s.Messages} {
		for _, message := range messages {
			// Injected reflections quote the unknown identifiers; they must not make those identifiers known.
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

// ranToolThisRun reports whether any tool result was recorded since the current run began.
func (s *Session) ranToolThisRun() bool {
	for i := s.runStart; i < len(s.Messages); i++ {
		if s.Messages[i].Role == "tool" {
			return true
		}
	}
	return false
}

func (s *Session) corruptedRunArtifacts() []string {
	fullByID := map[string]json.RawMessage{}
	for _, raw := range s.Artifacts {
		var meta struct {
			ID string `json:"artifact_id"`
		}
		if json.Unmarshal(raw, &meta) == nil && meta.ID != "" {
			fullByID[meta.ID] = raw
		}
	}
	isSummaryCorrupted := func(raw json.RawMessage) bool {
		var sum struct {
			SavedChecks *struct {
				Finite *bool `json:"finite"`
			} `json:"saved_signal_checks"`
			Inspection *struct {
				Finite    *bool `json:"finite"`
				EmptyFile bool  `json:"empty_file"`
			} `json:"inspection"`
		}
		if json.Unmarshal(raw, &sum) != nil {
			return false
		}
		return (sum.SavedChecks != nil && sum.SavedChecks.Finite != nil && !*sum.SavedChecks.Finite) ||
			(sum.Inspection != nil && ((sum.Inspection.Finite != nil && !*sum.Inspection.Finite) || sum.Inspection.EmptyFile))
	}
	seen := map[string]bool{}
	var broken []string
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
			if json.Unmarshal(raw, &rec) != nil || rec.ID == "" || seen[rec.ID] {
				continue
			}
			corrupted := isSummaryCorrupted(rec.Summary)
			if !corrupted && len(out.Artifact) > 2 && len(out.Artifacts) == 0 {
				corrupted = isSummaryCorrupted(out.Summary)
			}
			if !corrupted && len(fullByID[rec.ID]) > 2 {
				var full struct {
					Summary json.RawMessage `json:"summary"`
				}
				if json.Unmarshal(fullByID[rec.ID], &full) == nil {
					corrupted = isSummaryCorrupted(full.Summary)
				}
			}
			if corrupted {
				seen[rec.ID] = true
				broken = append(broken, rec.ID)
			}
		}
	}
	sort.Strings(broken)
	return broken
}

// CompletionCheck is a FinishTurn hook in the spirit of Codex plan closure and Claude Code Stop hooks. A candidate
// final answer returns to the model, at most maxRounds times per run, only for checkable gaps: steps of this run's own
// plan that were never closed, or identifiers that never appeared in the session. It never asks for disclaimers.
func CompletionCheck(maxRounds int) func(context.Context, *Session, string) (bool, string) {
	return func(ctx context.Context, s *Session, answer string) (bool, string) {
		if ctx.Err() != nil || s.PendingInput != nil {
			return false, ""
		}
		processing := s.preprocessingProblems()
		if s.completionChecks >= maxRounds {
			if len(processing) > 0 {
				s.CompletionFailure = strings.Join(processing, "\n")
			}
			return false, ""
		}
		var problems []string
		problems = append(problems, processing...)
		if open := s.currentOpenSteps(); len(open) > 0 {
			names := make([]string, len(open))
			for i, step := range open {
				names[i] = fmt.Sprintf("%s（%s）", step.Step, step.Status)
			}
			problems = append(problems, "本次 update_plan 中仍有未关闭的步骤："+strings.Join(names, "；")+"。继续执行这些步骤直到交付；确实无法完成的步骤用 update_plan 标为 blocked 或 cancelled 并写明原因，然后再给最终回复。")
		}
		if !s.ranToolThisRun() && announcesUnexecutedWork(answer) {
			problems = append(problems, "回复宣布了要执行的分析步骤，但本次请求尚未调用任何工具，结果与图表都还不存在。现在调用工具实际执行；若无法执行，直接说明原因，不要写成已完成或给出占位链接。")
		} else if !s.ranToolThisRun() && claimsUnverifiedExecution(answer) && (s.runStart == 0 || !s.referencesKnownArtifact(answer)) {
			problems = append(problems, "回复宣称已完成数据处理、绘图或保存了产物，但本次请求尚未调用任何工具，没有任何计算实际发生也没有任何新产物落盘。严禁在调用工具前编造已完成结果或占位编号（如 art_...）；请立即调用对应工具（例如 preprocess、plot、segment_signal、extract_features 或 run_python）实际执行，待工具返回真实结果后再回答。")
		}
		if s.ranSegmentWithoutFeatures() && featureClaimRe.MatchString(answer) {
			problems = append(problems, "本次仅调用了 segment_signal 生成窗口索引表（不含任何频带功率、差分熵、Hjorth 或不对称数值），尚未调用 extract_features 或 run_python。严禁在未提取特征的情况下编造数值表或声称特征已计算；请立即使用刚生成的 windows_id 调用 extract_features（情绪分析还需调用 save_emotion_assessment）后再基于真实返回值回答。")
		} else if featID := s.missingEmotionAssessmentFeatureID(); featID != "" {
			problems = append(problems, "本次已基于特征产物 "+featID+" 完成情绪审阅，但尚未调用 save_emotion_assessment 将情绪评审记录落盘。请立即调用 save_emotion_assessment(features_id=\""+featID+"\", ...) 保存（仅汇报测量用 assessment_status=\"unassessed\"、label=null；给出候选判断用 assessment_status=\"hypothesis\" 并按用户要求传入 labels 与 rationale），保存成功后再给出最终回复。")
		}
		if unknown := s.unknownReferences(answer); len(unknown) > 0 {
			if !s.ranToolThisRun() {
				problems = append(problems, "回复引用了本会话中不存在的编号："+strings.Join(unknown, "、")+"，且本次请求尚未调用任何工具。绝不能把不存在的编号换成另一个编造编号；请立即调用对应工具（如 plot、segment_signal、extract_features、preprocess）生成真实产物后再引用其返回的 artifact_id。")
			} else {
				problems = append(problems, "回复引用了本会话中不存在的编号："+strings.Join(unknown, "、")+"。只使用工具结果或 latest_context 中出现过的 artifact_id、manifest_id 和引用编号，改正后重新给出最终回复。")
			}
		}
		if broken := s.corruptedRunArtifacts(); len(broken) > 0 {
			referenced := false
			for _, id := range broken {
				if strings.Contains(answer, id) {
					referenced = true
					break
				}
			}
			if referenced {
				problems = append(problems, "回复引用的交付产物包含 NaN/Inf 非有限数值或为空文件："+strings.Join(broken, "、")+"。请检查计算过程（如滤波发散、除零或空切片）并重新生成有效产物后再交付。")
			}
		}
		if len(problems) == 0 {
			return false, ""
		}
		s.completionChecks++
		return true, strings.Join(problems, "\n")
	}
}
