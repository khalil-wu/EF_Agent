// Package hooks holds the EEG-specific behaviour attached to the loop. The loop knows nothing about EEG.
package hooks

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"eegagent/gateway/internal/agent"
	"eegagent/gateway/internal/artifacts"
	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/llm"
	"eegagent/gateway/internal/skills"
)

type llmMessages = llm.Message

const maxToolResultChars = 12000 // ≈ 4k tokens; larger results are summarized and kept on disk

var fileRefTagRe = regexp.MustCompile(`(?s)<file_references>.*?</file_references>`)

// Retrieval is what the knowledge layer returns for a query: text chunks plus graph facts and linked entities.
type Retrieval struct {
	Chunks   []json.RawMessage `json:"chunks"`
	Facts    []json.RawMessage `json:"facts"`
	Entities []json.RawMessage `json:"entities"`
	Path     []json.RawMessage `json:"path,omitempty"`
}

// Retriever fetches knowledge for a query (wired to the worker's search_knowledge tool). May be nil.
type Retriever func(ctx context.Context, query string, k int, sessionID string) (*Retrieval, error)

// Build returns the hook set: knowledge retrieval, visibility + permission + requires gating, result
// truncation, and manifest/artifact capture.
func Build(all map[string]contracts.ToolDefinition, storageDir string, retrieve Retriever) agent.Hooks {
	return agent.Hooks{
		PrepareTool: func(_ context.Context, s *agent.Session, call agent.ToolCall) (agent.ToolCall, error) {
			if call.Name != "preprocess" {
				return fillRecordID(all, s, call)
			}
			prepared, err := groundPreprocessOrder(s, call)
			var args json.RawMessage
			if err == nil {
				args, err = contracts.CompilePreprocessPlan(prepared.Args)
			}
			if err != nil {
				if len(s.Preprocessing) == 0 {
					s.Preprocessing = []*agent.PreprocessState{{Lineage: map[string]int{}, Issues: []string{err.Error()}}}
				}
				return call, err
			}
			call.Args = args
			return call, nil
		},
		PrepareRequest: func(ctx context.Context, s *agent.Session, _ *string) error {
			if retrieve == nil {
				return nil
			}
			last := strings.TrimSpace(fileRefTagRe.ReplaceAllString(lastUserText(s.Messages), ""))
			if last == "" || !needsKnowledge(last) {
				s.Knowledge, s.KnowledgeFacts, s.KnowledgeQuery = nil, nil, ""
				s.KnowledgeUpdated = false
				return nil
			}
			q := last
			if s.ActiveSkill != nil {
				q = s.ActiveSkill.Name + " " + q
			}
			if q == s.KnowledgeQuery {
				return nil
			}
			res, err := retrieve(ctx, q, 4, s.ID)
			if err != nil || res == nil {
				s.Knowledge, s.KnowledgeFacts, s.KnowledgeQuery = nil, nil, ""
				s.KnowledgeUpdated = false
				return nil
			}
			if len(res.Chunks) == 0 && len(res.Facts) == 0 {
				s.Knowledge, s.KnowledgeFacts, s.KnowledgeQuery = nil, nil, ""
				s.KnowledgeUpdated = false
				return nil
			}
			body, _ := json.Marshal(res)
			_ = json.Unmarshal(budgetRetrieval(body, maxToolResultChars), res)
			s.KnowledgeQuery = q
			s.Knowledge = res.Chunks
			s.RememberSources(res.Chunks)
			s.KnowledgeFacts = res.Facts
			s.KnowledgeUpdated = true
			return nil
		},

		BeforeTool: func(_ context.Context, s *agent.Session, c agent.ToolCall) (bool, string) {
			if c.Name == "read_skill" || c.Name == "request_user_input" || c.Name == "inspect_image" || c.Name == "update_plan" {
				return false, ""
			}
			def, ok := all[c.Name]
			if !ok {
				return true, "工具未登记：" + c.Name
			}
			visible := false
			for _, n := range skills.VisibleTools(s.ActiveSkill) {
				if n == c.Name {
					visible = true
					break
				}
			}
			if !visible {
				return true, fmt.Sprintf("工具 %s 在当前 skill 下不可见；先用 read_skill 激活包含它的 skill", c.Name)
			}
			if contracts.PermissionMode(def.PermissionModeMin).Rank() > s.Mode.Rank() {
				return true, fmt.Sprintf("当前模式 %s 不允许 %s（需要 %s）；请告知用户切换模式", s.Mode, c.Name, def.PermissionModeMin)
			}
			if reason := checkPreprocessSource(storageDir, s, c); reason != "" {
				return true, reason
			}
			if blocked, reason := beforePreprocess(s, c); blocked {
				return true, reason
			}
			if def.Requires == nil {
				return false, ""
			}
			var args map[string]any
			_ = json.Unmarshal(c.Args, &args)
			str := func(k string) string {
				if v, ok := args[k].(string); ok {
					return v
				}
				return ""
			}
			for argName, wantKind := range def.Requires.ArtifactKind {
				id := str(argName)
				if id == "" {
					return true, fmt.Sprintf("参数 %s 缺失，需要一个 %s 产物 id", argName, wantKind)
				}
				rec, err := artifacts.Load(storageDir, id)
				if err != nil {
					return true, fmt.Sprintf("参数 %s=%s 不是已登记的产物；只能引用工具结果或 runtime_context 里出现过的 artifact_id", argName, id)
				}
				if rec.Kind != wantKind {
					return true, fmt.Sprintf("参数 %s 需要 kind=%s 的产物，%s 是 kind=%s；请先用 %s 生成正确的产物", argName, wantKind, id, rec.Kind, producerFor(wantKind))
				}
			}
			for argName, steps := range def.Requires.ProvenanceSteps {
				id := str(argName)
				if !strings.HasPrefix(id, "art_") {
					return true, fmt.Sprintf("参数 %s 需要包含 %s 步骤的处理产物", argName, strings.Join(steps, ", "))
				}
				rec, err := artifacts.Load(storageDir, id)
				if err != nil {
					return true, fmt.Sprintf("无法核对 %s 的处理链：%v", id, err)
				}
				for _, st := range steps {
					if !rec.HasStep(st) {
						return true, fmt.Sprintf("前置条件不满足：%s 的处理链里没有 %s。先用 preprocess 做 %s，再调用 %s", id, st, st, c.Name)
					}
				}
			}
			if len(def.Requires.ManifestFieldsKnown) > 0 {
				mid := str("manifest_id")
				if mid == "" {
					mid = str("source_id")
				}
				for _, m := range s.Manifests {
					if m.ManifestID != mid {
						continue
					}
					for _, f := range def.Requires.ManifestFieldsKnown {
						if f == "channel_layout" && (m.ChannelLayout == nil || m.ChannelLayout.Source == "unknown") {
							return true, "前置条件不满足：通道名未知。先用 device_lookup 或向用户询问通道布局"
						}
						if f == "unit" && (m.Unit == nil || m.Unit.Source == "unknown") {
							return true, "前置条件不满足：单位未知。先向用户确认单位"
						}
					}
				}
			}
			if storageDir != "" {
				if blocked, reason := checkFeaturePassbandConflict(storageDir, s, c); blocked {
					return true, reason
				}
			}
			return false, ""
		},

		AfterTool: func(_ context.Context, s *agent.Session, c agent.ToolCall, result json.RawMessage, isErr bool) (json.RawMessage, bool) {
			isKnowledge := c.Name == "search_knowledge" || c.Name == "knowledge_graph"
			if !isErr && isKnowledge {
				result = budgetRetrieval(result, maxToolResultChars)
			}
			// A failed script can still return files and records completed before its error or cancellation.
			if !isErr || c.Name == "run_python" {
				if c.Name == "workspace_files" {
					var relocated struct {
						Moves []contracts.FileMove `json:"relocations"`
					}
					json.Unmarshal(result, &relocated)
					contracts.UpdatePaths(s.Manifests, relocated.Moves)
				}
				if isKnowledge || c.Name == "read_document" {
					var evidence Retrieval
					if json.Unmarshal(result, &evidence) == nil {
						s.RememberSources(evidence.Chunks)
					}
				}
				if c.Name == "check_model_compat" {
					var a struct {
						ManifestID string `json:"manifest_id"`
					}
					var out struct {
						Compat []contracts.CompatResult `json:"compat"`
					}
					_ = json.Unmarshal(c.Args, &a)
					if json.Unmarshal(result, &out) == nil {
						for _, m := range s.Manifests {
							if m.ManifestID == a.ManifestID {
								m.Compat = out.Compat
							}
						}
					}
				}
				var out struct {
					Manifest  *contracts.Manifest   `json:"manifest"`
					Manifests []*contracts.Manifest `json:"manifests"`
					Artifact  json.RawMessage       `json:"artifact"`
					Artifacts []json.RawMessage     `json:"artifacts"`
					Files     []string              `json:"files"`
				}
				if json.Unmarshal(result, &out) == nil {
					if out.Manifest != nil {
						out.Manifests = append(out.Manifests, out.Manifest)
					}
					for _, manifest := range out.Manifests {
						replaced := false
						for i, m := range s.Manifests {
							if m.SameRecord(manifest) {
								manifest.OriginalName = m.OriginalName
								manifest.UploadGroupID = m.UploadGroupID
								s.Manifests[i] = manifest
								replaced = true
							}
						}
						if !replaced {
							s.Manifests = append(s.Manifests, manifest)
						}
					}
					if len(out.Artifact) > 2 {
						addArtifact(s, out.Artifact)
					}
					for _, a := range out.Artifacts {
						if len(a) > 2 {
							addArtifact(s, a)
						}
					}
					for _, f := range out.Files {
						addScratch(s, f)
					}
				}
			}
			result, isErr = afterPreprocess(storageDir, s, c, result, isErr)
			if c.Name == "recognize_emotion" {
				// Updated facts already live in latest_context; don't send their full duplicate records.
				var fields map[string]json.RawMessage
				_ = json.Unmarshal(result, &fields)
				delete(fields, "manifests")
				result, _ = json.Marshal(fields)
			}
			if c.Name == "analyze_signal" && !isErr {
				var fields map[string]json.RawMessage
				_ = json.Unmarshal(result, &fields)
				// Source records and artifacts are already in latest_context; keep the measured summary and result links here.
				delete(fields, "manifest")
				delete(fields, "artifacts")
				result, _ = json.Marshal(fields)
			} else if !isErr {
				result = dedupArtifactSummaryForModel(result)
			}
			// read_document already limits the returned text; its duplicate citation view is intentional.
			if len(result) > maxToolResultChars && c.Name != "read_document" && !isKnowledge {
				return budgetToolResult(result, maxToolResultChars), isErr
			}
			return result, isErr
		},
	}
}

// VisibilityOnly is the "no_requires" ablation: keeps visibility and permission gating, drops precondition checks.
func VisibilityOnly(all map[string]contracts.ToolDefinition) func(context.Context, *agent.Session, agent.ToolCall) (bool, string) {
	stripped := map[string]contracts.ToolDefinition{}
	for k, v := range all {
		v.Requires = nil
		stripped[k] = v
	}
	return Build(stripped, "", nil).BeforeTool
}

func addArtifact(s *agent.Session, raw json.RawMessage) {
	var idOnly struct {
		ID string `json:"artifact_id"`
	}
	_ = json.Unmarshal(raw, &idOnly)
	if idOnly.ID == "" {
		return
	}
	for _, a := range s.Artifacts {
		var e struct {
			ID string `json:"artifact_id"`
		}
		if json.Unmarshal(a, &e) == nil && e.ID == idOnly.ID {
			return
		}
	}
	s.Artifacts = append(s.Artifacts, raw)
}

// dedupArtifactSummaryForModel strips the duplicate copy of summary/analysis inside result.artifact when
// the top-level tool response already carries summary, cutting per-turn context bloat without touching UI events.
func dedupArtifactSummaryForModel(result json.RawMessage) json.RawMessage {
	var fields map[string]json.RawMessage
	if json.Unmarshal(result, &fields) != nil || len(fields["summary"]) == 0 || len(fields["artifact"]) == 0 {
		return result
	}
	var art map[string]json.RawMessage
	if json.Unmarshal(fields["artifact"], &art) != nil {
		return result
	}
	if _, dup := art["summary"]; !dup {
		return result
	}
	delete(art, "summary")
	delete(art, "analysis")
	compactArt, err := json.Marshal(art)
	if err != nil {
		return result
	}
	fields["artifact"] = compactArt
	out, err := json.Marshal(fields)
	if err != nil {
		return result
	}
	return out
}

func addScratch(s *agent.Session, f string) {
	for _, x := range s.ScratchFiles {
		if x == f {
			return
		}
	}
	s.ScratchFiles = append(s.ScratchFiles, f)
}

func lastUserText(msgs []llmMessages) string {
	for i := len(msgs) - 1; i >= 0; i-- {
		m := msgs[i]
		if m.Role != "user" {
			continue
		}
		t := strings.TrimSpace(m.Content)
		if t == "" || strings.HasPrefix(t, "<") {
			continue
		}
		return t
	}
	return ""
}

// Automatic retrieval serves method and evidence questions. The model can still call
// search_knowledge explicitly when a practical analysis needs a specific source.
func needsKnowledge(text string) bool {
	methodQuestion := mentionsAny(text, "什么是", "是什么", "是什么意思", "为什么", "为何", "原理", "依据", "证据", "文献", "论文", "定义", "规范", "区别", "怎么解释", "意味着", "可靠性", "泛化", "适合", "怎么选", "如何选择", "合理", "阈值", "标准流程", "优缺点", "公式", "生理机制", "数学定义",
		"what is", "what does", "why ", "how come", "definition", "meaning of", "principle", "mechanism", "evidence", "literature", "paper", "citation", "rationale", "difference between", "how to choose", "which method", "appropriate", "suitable", "reliab", "generaliz", "pros and cons", "formula", "interpret")
	eegTopic := mentionsAny(text, "EEG", "脑电", "alpha", "beta", "delta", "theta", "gamma", "α", "β", "δ", "θ", "γ", "伪迹", "ICA", "ASR", "ICLabel", "RANSAC", "PREP", "ERP", "ERSP", "wPLI", "PLV", "PPC", "FOOOF", "specparam", "Hjorth", "Welch", "PSD", "差分熵", "连接性", "情绪", "通道", "采样", "电极", "滤波", "功率", "节律", "睡眠", "纺锤波", "慢波", "AASM", "REM", "SSVEP", "P300", "运动想象", "多模态", "面部表情", "CAMER", "EEGNet", "EEGPT", "LaBraM", "NeuroLM", "BIOT", "DEAP", "AMIGOS", "MAHNOB", "EAV", "Emotiv", "OpenBCI", "BioSemi", "BrainVision",
		"artifact", "artefact", "emotion", "channel", "electrode", "sampling", "filter", "bandpower", "band power", "spectr", "rhythm", "sleep", "spindle", "differential entropy", "connectivity", "asymmetry", "valence", "arousal", "facial")
	capabilityQuestion := mentionsAny(text, "能不能", "能否", "可以用", "能做", "可用于") &&
		mentionsAny(text, "CAMER", "EEGPT", "EEGNet", "LaBraM", "NeuroLM", "BIOT")
	return eegTopic && (methodQuestion || capabilityQuestion)
}

func producerFor(kind string) string {
	switch kind {
	case "windows":
		return "segment_signal"
	case "features":
		return "extract_features"
	case "normalized_signal":
		return "preprocess"
	case "emotion_assessment":
		return "save_emotion_assessment"
	default:
		return "对应的工具"
	}
}

var provBandpassStepRe = regexp.MustCompile(`^bandpass_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)(?:_fir)?$`)

// checkFeaturePassbandConflict blocks extract_features only when custom_bands is explicitly supplied and every
// requested band lies completely outside the confirmed irreversible passband of the source signal.
func checkFeaturePassbandConflict(storageDir string, s *agent.Session, c agent.ToolCall) (bool, string) {
	if c.Name != "extract_features" {
		return false, ""
	}
	var a struct {
		WindowsID   string               `json:"windows_id"`
		CustomBands map[string][]float64 `json:"custom_bands"`
	}
	if json.Unmarshal(c.Args, &a) != nil || a.WindowsID == "" || len(a.CustomBands) == 0 {
		return false, ""
	}
	rec, err := artifacts.Load(storageDir, a.WindowsID)
	if err != nil {
		return false, ""
	}
	lowLim := 0.0
	highLim := math.Inf(1)
	for _, st := range rec.Provenance.Steps {
		if m := provBandpassStepRe.FindStringSubmatch(st); len(m) == 3 {
			if lo, err1 := strconv.ParseFloat(m[1], 64); err1 == nil {
				lowLim = math.Max(lowLim, lo)
			}
			if hi, err2 := strconv.ParseFloat(m[2], 64); err2 == nil {
				highLim = math.Min(highLim, hi)
			}
		}
	}
	for _, mid := range rec.SourceManifestIDs {
		for _, m := range s.Manifests {
			if m.ManifestID != mid || len(m.MetadataEvidence) == 0 {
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
	return true, fmt.Sprintf("前置物理条件冲突：源信号已完成不可逆滤波（有效通带 %s），custom_bands 所请求的频带全部位于阻带内，提取结果仅为滤波器残余响应而非真实脑电节律。请直接向用户说明通带外频段无法恢复，或改提有效通带内的频带。", desc)
}

func mentionsAny(s string, words ...string) bool {
	l := strings.ToLower(s)
	for _, w := range words {
		if strings.Contains(l, strings.ToLower(w)) {
			return true
		}
	}
	return false
}
