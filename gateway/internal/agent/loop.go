// Package agent runs the streaming tool-execution loop over internal/harness primitives
// while preserving full API compatibility with existing server, session, and hook callers.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/domain/eeg"
	"eegagent/gateway/internal/harness"
	"eegagent/gateway/internal/llm"
	"eegagent/gateway/internal/skills"
)

const DefaultMaxTurns = 32

var ErrTurnBudget = errors.New("已达到本轮执行轮数上限")

// Event is what the loop emits over SSE.
type Event struct {
	Type           string          `json:"type"`
	Timestamp      time.Time       `json:"ts"`
	MessageID      string          `json:"message_id,omitempty"`
	RunID          string          `json:"run_id,omitempty"`
	Sequence       uint64          `json:"sequence,omitempty"`
	Text           string          `json:"text,omitempty"`
	ToolCallID     string          `json:"tool_call_id,omitempty"`
	ToolName       string          `json:"tool_name,omitempty"`
	Args           json.RawMessage `json:"args,omitempty"`
	Result         json.RawMessage `json:"result,omitempty"`
	IsError        bool            `json:"is_error,omitempty"`
	Skill          string          `json:"skill,omitempty"`
	Reason         string          `json:"reason,omitempty"`
	Turn           int             `json:"turn,omitempty"`
	Phase          string          `json:"phase,omitempty"`
	Visibility     string          `json:"visibility,omitempty"`
	CitationIDs    []string        `json:"citation_ids,omitempty"`
	ArgumentsError string          `json:"arguments_error,omitempty"`
	RawArguments   string          `json:"raw_arguments,omitempty"`
}

// Hooks are the extension points invoked around model requests, tool calls, and turn completion.
type Hooks struct {
	PrepareTool    func(ctx context.Context, s *Session, call ToolCall) (ToolCall, error)
	PrepareRequest func(ctx context.Context, s *Session, system *string) error
	BeforeTool     func(ctx context.Context, s *Session, call ToolCall) (blocked bool, reason string)
	AfterTool      func(ctx context.Context, s *Session, call ToolCall, result json.RawMessage, isErr bool) (json.RawMessage, bool)
	FinishTurn     func(ctx context.Context, s *Session, answer string) (cont bool, injected string)
}

type ToolCall struct {
	ID             string
	Name           string
	Args           json.RawMessage
	ArgumentsError string
}

// ToolExecutor runs a named tool with JSON args (the worker client in production).
type ToolExecutor interface {
	Call(ctx context.Context, name string, args json.RawMessage) (json.RawMessage, error)
}

type ProgressToolExecutor interface {
	CallWithProgress(context.Context, string, json.RawMessage, func(json.RawMessage)) (json.RawMessage, error)
}

// Session holds the conversation transcript, domain extension state, and execution evidence ledger.
type Session struct {
	ID                 string
	Title              string
	ParentSessionID    string
	DeletedAt          *time.Time
	Mode               contracts.PermissionMode
	Messages           []llm.Message
	ArchivedMessages   []llm.Message
	Manifests          []*contracts.Manifest
	StagedManifests    []*contracts.Manifest
	Previews           map[string]json.RawMessage
	Artifacts          []json.RawMessage
	ScratchFiles       []string
	Knowledge          []json.RawMessage
	Sources            map[string]json.RawMessage
	KnowledgeFacts     []json.RawMessage
	KnowledgeQuery     string
	KnowledgeUpdated   bool
	Summaries          []string
	Usage              []TurnUsage
	ActiveSkill        *skills.Skill
	Plan               []PlanStep
	CurrentUserRequest string
	DomainState        map[string]json.RawMessage
	Ledger             *harness.ExecutionEvidenceLedger
	StopState          harness.StopHookState
	// Legacy compatibility mirrors synchronized with DomainState["eeg.preprocess"].
	PreprocessRequest   string
	Preprocessing       []*PreprocessState
	CompletionFailure   string
	ToolErrors          int
	Turn                int
	CreatedAt           time.Time
	UpdatedAt           time.Time
	Running             bool
	LastError           string
	LastStopped         bool
	LastStopReason      string
	Runs                []*RunRecord
	LLMModel            string
	VisionModel         string
	ImageObservations   map[string]string
	WorkspaceID         string
	PendingInput        *InputRequest
	mu                  sync.Mutex
	steerMu             sync.Mutex
	steer               []llm.Message
	runSeq              int
	planRun             int
	completionChecks    int
	runStart            int
	toolsSinceStopBlock int
}

// RunRecord describes delivery state, independently of model steps and disk checkpoints.
type RunRecord struct {
	ID             string     `json:"id"`
	Status         string     `json:"status"`
	Reason         string     `json:"reason,omitempty"`
	StartedAt      time.Time  `json:"started_at"`
	FinishedAt     *time.Time `json:"finished_at,omitempty"`
	MessageIDs     []string   `json:"message_ids,omitempty"`
	FinalMessageID string     `json:"final_message_id,omitempty"`
}

// SessionCarrier implementation for clean domain plugin access.
func (s *Session) SessionID() string { return s.ID }
func (s *Session) CurrentRunSeq() int {
	if s.runSeq == 0 {
		return 1
	}
	return s.runSeq
}
func (s *Session) CurrentTurn() int { return s.Turn }

func (s *Session) CurrentUserPrompt() string {
	if s.CurrentUserRequest != "" {
		return s.CurrentUserRequest
	}
	if s.PreprocessRequest != "" {
		return s.PreprocessRequest
	}
	for i := len(s.Messages) - 1; i >= 0; i-- {
		m := s.Messages[i]
		if m.Role == "user" && !strings.HasPrefix(strings.TrimSpace(m.Content), "<") {
			return m.Content
		}
	}
	return ""
}

func (s *Session) EvidenceLedger() *harness.ExecutionEvidenceLedger {
	if s.Ledger == nil {
		s.Ledger = harness.NewLedger()
	}
	return s.Ledger
}

func (s *Session) GetDomainState(key string, dst any) bool {
	if s.DomainState == nil {
		return false
	}
	raw, ok := s.DomainState[key]
	if !ok || len(raw) == 0 {
		return false
	}
	return json.Unmarshal(raw, dst) == nil
}

func (s *Session) SetDomainState(key string, val any) {
	if s.DomainState == nil {
		s.DomainState = map[string]json.RawMessage{}
	}
	if val == nil {
		delete(s.DomainState, key)
		return
	}
	if raw, err := json.Marshal(val); err == nil {
		s.DomainState[key] = raw
	}
}

type TurnUsage struct {
	Turn             int      `json:"turn"`
	Kind             string   `json:"kind"`
	ElapsedMS        int64    `json:"elapsed_ms"`
	PromptTokens     int      `json:"prompt_tokens,omitempty"`
	CompletionTokens int      `json:"completion_tokens,omitempty"`
	CachedTokens     *int     `json:"cached_tokens,omitempty"`
	Completed        bool     `json:"completed"`
	VisibleTools     []string `json:"visible_tools,omitempty"`
	InputEstimate    int      `json:"input_tokens_estimate,omitempty"`
}

// Steer queues a user message to be injected after the current tool batch.
func (s *Session) Steer(text string, presentation *llm.InputPresentation) {
	s.steerMu.Lock()
	defer s.steerMu.Unlock()
	now := time.Now()
	s.steer = append(s.steer, llm.Message{Role: "user", Origin: "user", Content: text, Presentation: presentation, Timestamp: &now})
}

func (s *Session) DrainSteering() []llm.Message {
	s.steerMu.Lock()
	defer s.steerMu.Unlock()
	out := s.steer
	s.steer = nil
	return out
}

// Compactor shrinks the transcript when it grows past the budget. Nil disables compaction.
type Compactor func(ctx context.Context, s *Session, emit func(Event)) error

type Config struct {
	LLM                      *llm.Client
	VisionLLM                *llm.Client
	StorageDir               string
	Executor                 ToolExecutor
	AllTools                 map[string]contracts.ToolDefinition
	Skills                   []*skills.Skill
	SystemFn                 func(s *Session) string
	FileCtxFn                func(s *Session) string
	Hooks                    Hooks
	Compact                  Compactor
	Checkpoint               func(*Session) error
	MaxTurns                 int
	MaxToolsPer              int
	InputPresentation        *llm.InputPresentation
	Ablations                []string
	DisablePreflightContract bool
	DisableEvidenceLedger    bool
	DisableDAGInvalidation   bool
	LeanPrompt               bool
	HiddenTools              func(s *Session) map[string]bool
}

// Run processes one user message. An empty userText resumes a failed request's retained transcript.
func Run(ctx context.Context, cfg Config, s *Session, userText string, emit func(Event)) (string, error) {
	if cfg.MaxTurns == 0 {
		cfg.MaxTurns = DefaultMaxTurns
	}
	if cfg.MaxToolsPer == 0 {
		cfg.MaxToolsPer = 8
	}
	s.mu.Lock()
	if s.LLMModel == "" && cfg.LLM != nil {
		s.LLMModel = cfg.LLM.Model
	}
	s.Running = true
	if len(cfg.Skills) == 0 {
		s.ActiveSkill = nil
	}
	s.LastError, s.LastStopped, s.LastStopReason = "", false, ""
	s.ToolErrors = 0
	s.runSeq++
	s.runStart = len(s.Messages)
	s.completionChecks = 0
	s.CompletionFailure = ""
	s.StopState = harness.NewStopHookState(harness.DefaultMaxTotalStopBlocks)
	s.toolsSinceStopBlock = 0
	if !cfg.DisableEvidenceLedger {
		_ = s.EvidenceLedger()
	}
	defer func() { s.Running = false; s.UpdatedAt = time.Now(); s.mu.Unlock() }()
	if s.Title == "" {
		s.Title = firstLine(userText, 40)
	}
	if s.CreatedAt.IsZero() {
		s.CreatedAt = time.Now()
	}

	if userText != "" {
		clearTransientReasoning(s)
		s.beginPreprocessRequest(userText)
		s.PendingInput = nil
		s.KnowledgeQuery = ""
		now := time.Now()
		s.Messages = append(s.Messages, llm.Message{Role: "user", Origin: "user", Content: userText, Presentation: cfg.InputPresentation, Timestamp: &now})
	} else {
		// Resuming an existing transcript: synchronize any legacy Preprocessing slice into DomainState.
		st := s.LoadPreprocessDomainState()
		s.SavePreprocessDomainState(st)
	}
	checkpoint := func() error {
		s.UpdatedAt = time.Now()
		if cfg.Checkpoint != nil {
			return cfg.Checkpoint(s)
		}
		return nil
	}
	if err := checkpoint(); err != nil {
		return "", fmt.Errorf("save conversation: %w", err)
	}
	emit(Event{Type: "agent_start", Timestamp: time.Now()})
	defer func() { emit(Event{Type: "agent_end", Timestamp: time.Now()}) }()

	var final string
	for turn := 1; turn <= cfg.MaxTurns; turn++ {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		s.Turn = turn
		emit(Event{Type: "turn_start", Timestamp: time.Now(), Turn: turn})
		if turn == 1 && isCrossModelVision(cfg) {
			_ = ensureImageObservations(ctx, cfg, s, userText, emit)
		}

		system := cfg.SystemFn(s)
		if cfg.Hooks.PrepareRequest != nil {
			if err := cfg.Hooks.PrepareRequest(ctx, s, &system); err != nil {
				return "", err
			}
		}
		if cfg.Compact != nil {
			if err := cfg.Compact(ctx, s, emit); err != nil {
				return "", fmt.Errorf("compaction: %w", err)
			}
		}
		if s.KnowledgeUpdated {
			s.KnowledgeUpdated = false
			if b, err := json.Marshal(map[string]any{"chunks": s.Knowledge, "facts": s.KnowledgeFacts}); err == nil {
				emit(Event{Type: "knowledge_retrieved", Timestamp: time.Now(), Result: b, Text: s.KnowledgeQuery})
			}
		}
		msgs := requestMessages(cfg, s, system, userText == "")

		specs := visibleToolSpecs(cfg, s)

		started := time.Now()
		messageID, messageEmit := startMessage(emit)
		text, reasoning, calls, usage, err := streamTurnWithReasoning(ctx, cfg.LLM, msgs, specs, messageEmit)
		s.recordUsage(turn, "analysis", started, usage, err == nil)
		row := &s.Usage[len(s.Usage)-1]
		row.InputEstimate = EstimateRequestTokens(msgs, specs)
		for _, spec := range specs {
			row.VisibleTools = append(row.VisibleTools, spec.Function.Name)
		}
		if err != nil {
			if text != "" {
				message := s.assistantMessage(text, "interrupted")
				message.MessageID = messageID
				s.Messages = append(s.Messages, message)
				messageEmit(Event{Type: "message_completed", Timestamp: time.Now(), Text: text, Phase: message.Phase, CitationIDs: message.CitationIDs})
			}
			if errors.Is(err, llm.ErrOutputLimit) {
				s.Messages = append(s.Messages, llm.Message{Role: "user", Origin: "harness", Content: "<generation_limit>上次回答达到输出长度上限。根据已完成的工具结果继续完成用户请求，省略已说过的内容；需要长代码时分段保存再执行。</generation_limit>"})
				if err := checkpoint(); err != nil {
					return "", err
				}
				emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
				continue
			}
			emit(Event{Type: "error", Timestamp: time.Now(), Text: err.Error()})
			return "", err
		}

		if len(calls) == 0 {
			message := s.assistantMessage(text, "final_answer")
			message.MessageID = messageID
			s.Messages = append(s.Messages, message)
			injected := s.DrainSteering()
			var reflection string
			if len(injected) == 0 && cfg.Hooks.FinishTurn != nil {
				if cont, inject := cfg.Hooks.FinishTurn(ctx, s, text); cont && inject != "" {
					reflection = inject
					message.Phase = "candidate"
					s.Messages[len(s.Messages)-1].Phase = message.Phase
					s.toolsSinceStopBlock = 0
				}
			}
			if s.CompletionFailure != "" {
				message.Phase = "rejected"
				s.Messages[len(s.Messages)-1].Phase = message.Phase
				messageEmit(Event{Type: "message_completed", Timestamp: time.Now(), Text: text, Phase: message.Phase})
				err := fmt.Errorf("completion_validation_failed: %s", s.CompletionFailure)
				emit(Event{Type: "error", Timestamp: time.Now(), Text: err.Error()})
				return text, errors.Join(err, checkpoint())
			}
			messageEmit(Event{Type: "message_completed", Timestamp: time.Now(), Text: text, Phase: message.Phase, CitationIDs: message.CitationIDs})
			final = text
			if len(injected) > 0 {
				for _, t := range injected {
					visible := t.Content
					if t.Presentation != nil {
						visible = t.Presentation.Text
					}
					emit(Event{Type: "steering_injected", Timestamp: time.Now(), Text: visible})
					s.beginPreprocessRequest(t.Content)
					s.Messages = append(s.Messages, t)
				}
				if err := checkpoint(); err != nil {
					return "", err
				}
				emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
				continue
			}
			if reflection != "" {
				emit(Event{Type: "reflection_created", Timestamp: time.Now(), Reason: reflection})
				s.Messages = append(s.Messages, llm.Message{Role: "user", Origin: "harness", Content: "<reflection>\n" + reflection + "\n</reflection>"})
				if err := checkpoint(); err != nil {
					return "", err
				}
				emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
				continue
			}
			clearTransientReasoning(s)
			if err := checkpoint(); err != nil {
				return "", err
			}
			emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
			return final, nil
		}

		asst := s.assistantMessage(text, "commentary")
		asst.MessageID = messageID
		asst.Reasoning = reasoning
		for _, c := range calls {
			var tc llm.ToolCall
			tc.ID, tc.Type = c.ID, "function"
			tc.ArgumentsError = c.ArgumentsError
			tc.Function.Name, tc.Function.Arguments = c.Name, string(c.Args)
			asst.ToolCalls = append(asst.ToolCalls, tc)
		}
		s.Messages = append(s.Messages, asst)
		messageEmit(Event{Type: "message_completed", Timestamp: time.Now(), Text: text, Phase: asst.Phase, CitationIDs: asst.CitationIDs})

		if isParallelSafeBatch(cfg.AllTools, calls, cfg.MaxToolsPer, s.PendingInput) {
			executeParallelReadonlyBatch(ctx, cfg, s, calls, messageEmit, emit)
			s.toolsSinceStopBlock += len(calls)
		} else {
			for i, c := range calls {
				if s.PendingInput != nil {
					result := json.RawMessage(`{"status":"awaiting_user","note":"等待用户回答，本调用未执行"}`)
					s.Messages = append(s.Messages, llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Name, Content: string(result)})
					continue
				}
				if i >= cfg.MaxToolsPer {
					result := errResultWithCategory("tool_budget", fmt.Sprintf("本轮最多执行 %d 个工具；此调用未执行。请先使用已完成结果，再按需分批调用。", cfg.MaxToolsPer), harness.ErrCatPrecondition)
					s.Messages = append(s.Messages, llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Name, Content: string(result)})
					emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: true})
					continue
				}
				if ctx.Err() != nil {
					s.Messages = append(s.Messages, llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Name, Content: string(errResult("stopped", "用户已停止执行"))})
					continue
				}
				var presentation json.RawMessage
				result, isErr := executeOne(ctx, cfg, s, c, func(event Event) {
					if event.Type == "tool_execution_end" {
						presentation = deliveryPresentation(event.Result)
					}
					messageEmit(event)
				})
				s.toolsSinceStopBlock++
				s.Messages = append(s.Messages, llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Name, Content: string(result), ToolPresentation: presentation})
				if isErr {
					s.ToolErrors++
				}
			}
		}
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if s.PendingInput != nil {
			if err := checkpoint(); err != nil {
				return "", err
			}
			emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
			return "", nil
		}
		for _, t := range s.DrainSteering() {
			visible := t.Content
			if t.Presentation != nil {
				visible = t.Presentation.Text
			}
			emit(Event{Type: "steering_injected", Timestamp: time.Now(), Text: visible})
			s.beginPreprocessRequest(t.Content)
			s.Messages = append(s.Messages, t)
		}
		if err := checkpoint(); err != nil {
			return "", err
		}
		emit(Event{Type: "turn_end", Timestamp: time.Now(), Turn: turn})
	}
	budgetErr := fmt.Errorf("%w（%d 轮）；已完成结果已保留，可继续处理未完成事项", ErrTurnBudget, cfg.MaxTurns)
	s.Messages = append(s.Messages, llm.Message{Role: "user", Origin: "harness", Content: "<reflection>\n本次执行达到轮数预算，工具已停止，任务尚未完成。只汇报工具已证实的已完成结果、未完成事项和实际存在的文件路径。明确这是未完成的部分结果，可以继续处理。\n</reflection>"})
	system := cfg.SystemFn(s)
	if cfg.Hooks.PrepareRequest != nil {
		if err := cfg.Hooks.PrepareRequest(ctx, s, &system); err != nil {
			return "", errors.Join(budgetErr, err)
		}
	}
	if cfg.Compact != nil {
		if err := cfg.Compact(ctx, s, emit); err != nil {
			return "", errors.Join(budgetErr, fmt.Errorf("compaction: %w", err))
		}
	}
	msgs := requestMessages(cfg, s, system, false)
	started := time.Now()
	messageID, messageEmit := startMessage(emit)
	text, _, usage, err := streamTurn(ctx, cfg.LLM, msgs, nil, messageEmit)
	s.recordUsage(cfg.MaxTurns+1, "partial", started, usage, err == nil)
	s.Usage[len(s.Usage)-1].InputEstimate = EstimateRequestTokens(msgs, nil)
	if text != "" {
		message := s.assistantMessage(text, "interrupted")
		message.MessageID = messageID
		s.Messages = append(s.Messages, message)
		messageEmit(Event{Type: "message_completed", Timestamp: time.Now(), Text: text, Phase: message.Phase, CitationIDs: message.CitationIDs})
	}
	return text, errors.Join(budgetErr, err, checkpoint())
}

func requestMessages(cfg Config, s *Session, system string, resuming bool) []llm.Message {
	msgs := make([]llm.Message, 0, len(s.Messages)+4)
	contractCtx := ""
	if !cfg.DisablePreflightContract {
		contractCtx = preprocessingContext(s)
	}
	if cfg.LeanPrompt {
		// Preserve canonical OpenAI/ChatML tool-use role sequence (assistant -> tool -> assistant):
		// fold session/file/runtime/contract context into system instead of appending a synthetic
		// trailing role="user" message after role="tool", which resets smaller models' turn state.
		dynCtx := strings.TrimSpace(cfg.FileCtxFn(s) + planContext(s) + contractCtx)
		sysFull := system
		if dynCtx != "" {
			sysFull = system + "\n\n<session_context>\n" + dynCtx + "\n</session_context>"
		}
		msgs = append(msgs, llm.Message{Role: "system", Content: sysFull})
		if len(s.Summaries) > 0 {
			msgs = append(msgs, llm.Message{Role: "user", Content: "<compaction_summary>\n" + s.Summaries[len(s.Summaries)-1] + "\n</compaction_summary>"})
		}
		msgs = append(msgs, s.Messages...)
		if !isCrossModelVision(cfg) {
			var imgs []llm.ImageInput
			for _, manifest := range s.Manifests {
				if manifest.Modality == "image" && manifest.VisionPath != "" {
					imgs = append(imgs, llm.ImageInput{Path: manifest.VisionPath, MediaType: manifest.MediaType, Name: manifest.OriginalName})
				}
			}
			if len(imgs) > 4 {
				imgs = imgs[len(imgs)-4:]
			}
			if len(imgs) > 0 {
				for i := len(msgs) - 1; i >= 0; i-- {
					if msgs[i].Role == "user" {
						msgs[i].Images = append(append([]llm.ImageInput(nil), msgs[i].Images...), imgs...)
						break
					}
				}
			}
		}
		if resuming && len(s.Messages) > 0 && s.Messages[len(s.Messages)-1].Role == "assistant" {
			msgs = append(msgs, llm.Message{Role: "user", Content: "上一次回复中断了。请基于已完成的工具结果继续完成用户请求，不要重复执行已完成的步骤。"})
		}
		return msgs
	}
	msgs = append(msgs, llm.Message{Role: "system", Content: system})
	if len(s.Summaries) > 0 {
		msgs = append(msgs, llm.Message{Role: "user", Content: "<compaction_summary>\n" + s.Summaries[len(s.Summaries)-1] + "\n</compaction_summary>"})
	}
	msgs = append(msgs, s.Messages...)
	progressCtx := publicProgressContext(s)
	latest := llm.Message{Role: "user", Content: "<latest_context>\n内部参考：当前工作区协议、文件与产物状态。继续处理最近的用户请求，按对话表达规则组织回复。\n" + cfg.FileCtxFn(s) + planContext(s) + contractCtx + progressCtx + "\n</latest_context>"}
	if !isCrossModelVision(cfg) {
		var imgs []llm.ImageInput
		for _, manifest := range s.Manifests {
			if manifest.Modality == "image" && manifest.VisionPath != "" {
				imgs = append(imgs, llm.ImageInput{Path: manifest.VisionPath, MediaType: manifest.MediaType, Name: manifest.OriginalName})
			}
		}
		if len(imgs) > 4 {
			imgs = imgs[len(imgs)-4:]
		}
		latest.Images = imgs
	}
	msgs = append(msgs, latest)
	if resuming && len(s.Messages) > 0 && s.Messages[len(s.Messages)-1].Role == "assistant" {
		msgs = append(msgs, llm.Message{Role: "user", Content: "上一次回复中断了。请基于已完成的工具结果继续完成用户请求，不要重复执行已完成的步骤。"})
	}
	return msgs
}

func publicProgressContext(s *Session) string {
	planVisible := false
	for i := len(s.Messages) - 1; i >= 0; i-- {
		message := s.Messages[i]
		if message.Role == "user" && !strings.HasPrefix(strings.TrimSpace(message.Content), "<") {
			break
		}
		if message.Role == "assistant" && strings.TrimSpace(message.Content) != "" {
			planVisible = true
		}
	}
	for i := len(s.Messages) - 1; i >= 0 && s.Messages[i].Role == "tool"; i-- {
		if eeg.IsSubstantiveAnalysisTool(s.Messages[i].Name) {
			return "\n<progress_context>\n最新一批分析结果已经返回。若还需继续执行，先用 1–2 句公开分析进展概括结果中的一项具体发现，以及它决定的下一步；出现错误时说明实际原因与修正动作，再调用下一批工具。读取 skill、查询目录等准备步骤无需逐条播报，已说过的计划不重复。任务已完成就直接给最终发现和产物。\n</progress_context>"
		}
	}
	if !planVisible {
		return "\n<progress_context>\n本次尚未发出公开工作计划。若需要继续多步分析，在第一批分析工具调用前先用 1–2 句公开工作计划说明要比较什么、怎样确认结果、将交付什么（必须与本轮实际 tool_calls 在同一回复中并发发出，严禁只发计划文字而不调用工具，严禁在工具返回前预写结论数值或任何 artifact:// 占位链接）；读取 skill 或目录只是准备，不代替这段说明。已有结果直接复用。问候、简单解释或只需给已有结果时直接回答。\n</progress_context>"
	}
	return ""
}

func (s *Session) recordUsage(turn int, kind string, started time.Time, usage *llm.Usage, completed bool) {
	row := TurnUsage{Turn: turn, Kind: kind, ElapsedMS: time.Since(started).Milliseconds(), Completed: completed}
	if usage != nil {
		row.PromptTokens, row.CompletionTokens, row.CachedTokens = usage.PromptTokens, usage.CompletionTokens, usage.CachedTokens()
	}
	s.Usage = append(s.Usage, row)
}

func stuckRepeatedFailureTools(s *Session) map[string]bool {
	if s == nil {
		return nil
	}
	var stuckName string
	streak := 0
	for i := len(s.Messages) - 1; i >= s.runStart; i-- {
		m := s.Messages[i]
		if m.Role == "assistant" {
			continue
		}
		if m.Role != "tool" {
			break
		}
		if !strings.Contains(m.Content, `"code":"repeated_failure"`) {
			break
		}
		if stuckName == "" {
			stuckName = m.Name
		}
		if m.Name != stuckName {
			break
		}
		streak++
	}
	if streak >= 3 && stuckName != "" {
		return map[string]bool{stuckName: true}
	}
	return nil
}

func visibleToolSpecs(cfg Config, s *Session) []llm.ToolSpec {
	active := s.ActiveSkill
	if len(cfg.Skills) == 0 {
		active = nil
	}
	names := skills.VisibleTools(active)
	var specs []llm.ToolSpec
	var hidden map[string]bool
	if cfg.HiddenTools != nil {
		hidden = cfg.HiddenTools(s)
	}
	stuck := stuckRepeatedFailureTools(s)
	for _, n := range names {
		if hidden[n] || stuck[n] {
			continue
		}
		if s.WorkspaceID == "" && eeg.RequiresAttachedWorkspace(n) {
			continue
		}
		if def, ok := cfg.AllTools[n]; ok {
			schema := def.InputSchema
			description := def.Description
			if n == "preprocess" && !cfg.DisablePreflightContract {
				schema = preprocessingSchema(schema)
				description = contracts.PreprocessPlanDescription
			}
			specs = append(specs, llm.NewToolSpec(def.Name, description, schema))
		}
	}
	if len(cfg.Skills) > 0 {
		specs = append(specs, llm.NewToolSpec("read_skill", "读取一个 skill 的完整说明。参数 name 取自 <available_skills>。读取后该 skill 被激活，作为本轮的方法建议。",
			json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"},"reference":{"type":"string","description":"skill 内 references/ 下的引用路径，如 references/api.md；也支持省略目录的 api.md。路径必须留在该 references 目录内。不填时读取 SKILL.md 正文。"}},"required":["name"]}`)))
	}
	specs = append(specs, planToolSpec())
	specs = append(specs, llm.NewToolSpec("request_user_input", "询问影响本次目标、结论或后续操作的关键疑问，包括数据缺项、分析范围、方法取舍和用户偏好。先使用已有信息与工具能查清的事实；常规步骤可自行决定，不重复询问或为普通知识问题弹窗。每次 1–3 个简短问题，实测参数用 number/text，分类偏好用 choice。调用后等待回答再继续。", json.RawMessage(inputRequestSchema)))
	if cfg.VisionLLM != nil && cfg.VisionLLM.Model != "" {
		specs = append(specs, inspectImageSpec())
	}
	sort.Slice(specs, func(i, j int) bool { return specs[i].Function.Name < specs[j].Function.Name })
	return specs
}

const maxIdenticalFailures = 2

func canonicalArgs(raw json.RawMessage) string {
	var value any
	if json.Unmarshal(raw, &value) != nil {
		return string(raw)
	}
	body, _ := json.Marshal(value)
	return string(body)
}

func parseToolErrorMessage(raw string) (bool, string, string) {
	failed, code, _, msg := harness.ParseErrorPayload(raw)
	return failed, code, msg
}

// HasActiveKnowledgeLookup reports whether the model already executed a successful
// search_knowledge or read_document call in the current run, avoiding redundant
// re-injection of the initial Turn-1 <knowledge> preview on subsequent turns.
func (s *Session) HasActiveKnowledgeLookup() bool {
	if s == nil {
		return false
	}
	for i := s.runStart; i < len(s.Messages); i++ {
		m := s.Messages[i]
		if m.Role != "tool" || (m.Name != "read_document" && m.Name != "search_knowledge") {
			continue
		}
		if failed, _, _, _ := harness.ParseErrorPayload(m.Content); !failed {
			return true
		}
	}
	return false
}

var deduplicableTools = map[string]bool{
	"segment_signal":   true,
	"extract_features": true,
	"preprocess":       true,
	"inspect_record":   true,
	"analyze_signal":   true,
	"read_document":    true,
	"search_knowledge": true,
	"clean_artifacts":  true,
}

// identicalSuccesses counts prior-turn successful executions of the exact same deterministic tool+args
// in the current run and collects any artifact/manifest IDs already produced by them.
// Calls belonging to the current assistant turn are excluded so same-turn batches are never disrupted.
func (s *Session) identicalSuccesses(c ToolCall) (int, []string) {
	if !deduplicableTools[c.Name] {
		return 0, nil
	}
	want := canonicalArgs(c.Args)
	// Exclude the latest assistant message (current turn's own tool batch).
	endIdx := len(s.Messages)
	for i := len(s.Messages) - 1; i >= s.runStart; i-- {
		if s.Messages[i].Role == "assistant" {
			endIdx = i
			break
		}
	}
	calls := map[string]bool{}
	count := 0
	seenID := map[string]bool{}
	var ids []string
	for i := s.runStart; i < endIdx; i++ {
		message := s.Messages[i]
		for _, call := range message.ToolCalls {
			if call.ID != c.ID && call.Function.Name == c.Name && canonicalArgs(json.RawMessage(call.Function.Arguments)) == want {
				calls[call.ID] = true
			}
		}
		if message.Role != "tool" || !calls[message.ToolCallID] {
			continue
		}
		if failed, _, _, _ := harness.ParseErrorPayload(message.Content); failed {
			continue
		}
		count++
		for _, id := range referenceID.FindAllString(message.Content, -1) {
			if !seenID[id] {
				seenID[id] = true
				ids = append(ids, id)
			}
		}
	}
	return count, ids
}

func repeatedSuccessPayload(toolName string, count int, ids []string) (json.RawMessage, bool) {
	idHint := ""
	if len(ids) > 0 {
		if len(ids) > 6 {
			ids = ids[:6]
		}
		idHint = "已有产物/编号：" + strings.Join(ids, "、") + "。"
	}
	if count >= 2 {
		msg := fmt.Sprintf("%s 已用完全相同的参数在本次请求中成功执行 %d 次，此次未重复执行。%s请立即复用已有结果进入下一步计算或给出最终回答，切勿继续重复调用。", toolName, count, idHint)
		return errResultWithCategory("repeated_call", msg, harness.ErrCatInvalidArgs), true
	}
	body, _ := json.Marshal(map[string]any{
		"status":       "ok",
		"reused":       true,
		"artifact_ids": ids,
		"note":         fmt.Sprintf("该完全相同的 %s 调用已在本轮成功执行，无需重复运行。%s请直接复用已有产物进入下一步（如 extract_features / run_python / 输出最终回答）。", toolName, idHint),
	})
	return body, false
}

func (s *Session) countPriorEmptySliceWarnings() int {
	n := 0
	for i := s.runStart; i < len(s.Messages); i++ {
		m := s.Messages[i]
		if m.Role == "tool" && m.Name == "run_python" && strings.Contains(m.Content, "Mean of empty slice") {
			n++
		}
	}
	return n
}

func topSearchChunkID(raw string) string {
	var parsed struct {
		Chunks []struct {
			ChunkID string `json:"chunk_id"`
		} `json:"chunks"`
	}
	if json.Unmarshal([]byte(raw), &parsed) != nil || len(parsed.Chunks) == 0 {
		return ""
	}
	return parsed.Chunks[0].ChunkID
}

func annotateRepeatedSearchResult(s *Session, toolName string, result json.RawMessage) json.RawMessage {
	if toolName != "search_knowledge" || len(result) == 0 {
		return result
	}
	topID := topSearchChunkID(string(result))
	if topID == "" {
		return result
	}
	samePrior := 0
	for i := s.runStart; i < len(s.Messages); i++ {
		m := s.Messages[i]
		if m.Role == "tool" && m.Name == "search_knowledge" && topSearchChunkID(m.Content) == topID {
			samePrior++
		}
	}
	if samePrior == 0 {
		return result
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(result, &obj) != nil || obj == nil {
		return result
	}
	warn := "本次 search_knowledge 返回的主匹配片段与前一次检索完全相同；继续微调 query 或保留 doc_type 过滤通常不会发现新文档。请去掉 doc_type 过滤、改用 read_document(doc_id=...) 阅读已命中文档，或基于当前已核验原文作答。"
	if samePrior >= 2 {
		warn = "【连续多次检索返回相同结果】本轮已有多次 search_knowledge 命中同一批片段（" + topID + "），请立即停止重复检索：若需完整内容请去掉 doc_type 或调用 read_document(doc_id=...)，否则直接基于已获得的真实片段组织最终回答。"
	}
	obj["search_loop_warning"], _ = json.Marshal(warn)
	if out, err := json.Marshal(obj); err == nil {
		return out
	}
	return result
}

func (s *Session) identicalFailures(c ToolCall) (int, harness.ErrorCategory, string) {
	want := canonicalArgs(c.Args)
	calls := map[string]bool{}
	count, last := 0, ""
	var lastCat harness.ErrorCategory
	for i := s.runStart; i < len(s.Messages); i++ {
		message := s.Messages[i]
		for _, call := range message.ToolCalls {
			if call.ID != c.ID && call.Function.Name == c.Name && canonicalArgs(json.RawMessage(call.Function.Arguments)) == want {
				calls[call.ID] = true
			}
		}
		if message.Role != "tool" || !calls[message.ToolCallID] {
			continue
		}
		if failed, code, cat, msg := harness.ParseErrorPayload(message.Content); failed {
			count++
			if code != "repeated_failure" {
				last = msg
				lastCat = cat
			}
		}
	}
	return count, lastCat, last
}

// consecutiveSameErrorStreak counts consecutive recent failures of the same tool sharing the normalized ErrorFingerprint.
func (s *Session) consecutiveSameErrorStreak(toolName, code, currentMsg string) int {
	if currentMsg == "" {
		return 0
	}
	wantFP := harness.ErrorFingerprint(toolName, code, currentMsg)
	streak := 0
	for i := len(s.Messages) - 1; i >= s.runStart; i-- {
		m := s.Messages[i]
		if m.Role != "tool" || m.Name != toolName {
			continue
		}
		failed, mCode, _, msg := harness.ParseErrorPayload(m.Content)
		if !failed {
			break
		}
		if mCode == "repeated_failure" {
			continue
		}
		if harness.ErrorFingerprint(toolName, mCode, msg) == wantFP {
			streak++
		} else {
			break
		}
	}
	return streak
}

func escalateRepeatedToolError(s *Session, toolName string, result json.RawMessage) json.RawMessage {
	failed, code, cat, msg := harness.ParseErrorPayload(string(result))
	if !failed || code == "repeated_failure" {
		return result
	}
	prior := s.consecutiveSameErrorStreak(toolName, code, msg)
	return harness.InjectLoopEscalation(result, prior+1, cat)
}

func deliveryPresentation(result json.RawMessage) json.RawMessage {
	var fields map[string]json.RawMessage
	_ = json.Unmarshal(result, &fields)
	view := map[string]json.RawMessage{}
	for _, key := range []string{"workspace_file", "workspace_files", "result_links"} {
		if value, present := fields[key]; present {
			view[key] = value
		}
	}
	if len(view) == 0 {
		return nil
	}
	body, _ := json.Marshal(view)
	return body
}

func recordGuardFailureInLedger(cfg Config, s *Session, c ToolCall, code string, cat harness.ErrorCategory, msg string) {
	if cfg.DisableEvidenceLedger {
		return
	}
	s.EvidenceLedger().Append(harness.EvidenceRecord{
		RunSeq:           s.CurrentRunSeq(),
		Turn:             s.Turn,
		CallID:           c.ID,
		ToolName:         c.Name,
		CanonicalArgsSHA: harness.CanonicalArgsDigest(c.Args),
		Succeeded:        false,
		ErrorCode:        code,
		ErrorCategory:    cat,
		ErrorMessage:     firstLine(msg, 180),
		ErrorFingerprint: harness.ErrorFingerprint(c.Name, code, msg),
	}, nil)
}

func resolvedToolDef(all map[string]contracts.ToolDefinition, name string) (contracts.ToolDefinition, bool) {
	def, ok := all[name]
	if !ok {
		return contracts.ToolDefinition{}, false
	}
	return eeg.EnrichToolDefinition(def), true
}

func executeOne(ctx context.Context, cfg Config, s *Session, c ToolCall, emit func(Event)) (json.RawMessage, bool) {
	if c.ArgumentsError != "" {
		// Notify PrepareTool when present so malformed preprocess calls still register pending diagnostics without masking bad_args.
		if cfg.Hooks.PrepareTool != nil && !cfg.DisablePreflightContract {
			_, _ = cfg.Hooks.PrepareTool(ctx, s, c)
		}
		result := errResultWithCategory("bad_args", c.ArgumentsError, harness.ErrCatInvalidArgs)
		recordGuardFailureInLedger(cfg, s, c, "bad_args", harness.ErrCatInvalidArgs, c.ArgumentsError)
		emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: true, ArgumentsError: c.ArgumentsError, RawArguments: string(c.Args)})
		return result, true
	}
	if count, cat, last := s.identicalFailures(c); count >= maxIdenticalFailures || (count >= 1 && cat == harness.ErrCatDomainInfeasible) {
		msg := fmt.Sprintf("%s 已用完全相同的参数在本次请求中失败 %d 次，此次未执行。上次错误：%s。重复调用不会得到不同结果：按错误修改参数、换用其他工具或方法，确实无法完成时向用户说明原因。", c.Name, count, last)
		if cat == "" {
			cat = harness.ErrCatInvalidArgs
		}
		result := errResultWithCategory("repeated_failure", msg, cat)
		emit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
		emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: true})
		return result, true
	}
	if scount, ids := s.identicalSuccesses(c); scount >= 1 {
		result, isErr := repeatedSuccessPayload(c.Name, scount, ids)
		emit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
		emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: isErr})
		return result, isErr
	}
	if cfg.Hooks.PrepareTool != nil && !cfg.DisablePreflightContract {
		prepared, err := cfg.Hooks.PrepareTool(ctx, s, c)
		if err != nil {
			cat := harness.ClassifyError("bad_plan", err.Error())
			result := escalateRepeatedToolError(s, c.Name, errResultWithCategory("bad_plan", err.Error(), cat))
			recordGuardFailureInLedger(cfg, s, c, "bad_plan", cat, err.Error())
			emit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
			emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: true})
			return result, true
		}
		c = prepared
	}
	emit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
	var result json.RawMessage
	isErr := false

	if cfg.Hooks.BeforeTool != nil {
		if blocked, reason := cfg.Hooks.BeforeTool(ctx, s, c); blocked {
			cat := harness.ClassifyError("blocked", reason)
			result = escalateRepeatedToolError(s, c.Name, errResultWithCategory("blocked", reason, cat))
			recordGuardFailureInLedger(cfg, s, c, "blocked", cat, reason)
			emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: result, IsError: true})
			return result, true
		}
	}

	var toolDef contracts.ToolDefinition
	switch c.Name {
	case "inspect_image":
		result, isErr = executeInspectImage(ctx, cfg, s, c.Args)
	case "update_plan":
		result, isErr = executePlan(s, c.Args)
	case "request_user_input":
		request, err := newInputRequest(c.ID, c.Args)
		if err != nil {
			result, isErr = errResultWithCategory("bad_question", err.Error(), harness.ErrCatInvalidArgs), true
			break
		}
		s.PendingInput = request
		result, _ = json.Marshal(map[string]any{"status": "awaiting_user", "request": request})
		emit(Event{Type: "user_input_requested", Timestamp: time.Now(), ToolCallID: c.ID, Result: result})
	case "read_skill":
		var a struct {
			Name      string `json:"name"`
			Reference string `json:"reference"`
		}
		_ = json.Unmarshal(c.Args, &a)
		found := false
		for _, sk := range cfg.Skills {
			if sk.Name == a.Name {
				if sk.DisableModelInvocation {
					found = true
					result, isErr = errResultWithCategory("manual_skill", "该 skill 仅允许用户通过 / 命令选择", harness.ErrCatPrecondition), true
					break
				}
				s.ActiveSkill = sk
				found = true
				emit(Event{Type: "skill_activated", Timestamp: time.Now(), Skill: sk.Name})
				var recommended, unavailable []string
				for _, name := range skills.VisibleTools(sk) {
					if _, ok := cfg.AllTools[name]; ok {
						recommended = append(recommended, name)
					} else {
						unavailable = append(unavailable, name)
					}
				}
				instructions, err := sk.Read(a.Reference)
				if err != nil {
					result, isErr = errResultWithCategory("skill_reference", err.Error(), harness.ErrCatInvalidArgs), true
					break
				}
				result, _ = json.Marshal(map[string]any{"status": "ok", "skill": sk.Name, "instructions": instructions,
					"recommended_tools": recommended, "unavailable_tools": unavailable})
			}
		}
		if !found {
			result, isErr = errResultWithCategory("unknown_skill", "no skill named "+a.Name, harness.ErrCatPrecondition), true
		}
	default:
		var ok bool
		toolDef, ok = resolvedToolDef(cfg.AllTools, c.Name)
		if !ok {
			result, isErr = errResultWithCategory("unknown_tool", "tool not visible or not registered: "+c.Name, harness.ErrCatPrecondition), true
			break
		}
		args := withSession(c.Args, s.ID)
		if s.WorkspaceID != "" {
			var input map[string]json.RawMessage
			json.Unmarshal(args, &input)
			input["_workspace_id"], _ = json.Marshal(s.WorkspaceID)
			args, _ = json.Marshal(input)
		}
		var body json.RawMessage
		var err error
		if executor, canStream := cfg.Executor.(ProgressToolExecutor); canStream && (toolDef.Async || toolDef.StreamsProgress) {
			body, err = executor.CallWithProgress(ctx, c.Name, args, func(progress json.RawMessage) {
				emit(Event{Type: "tool_execution_progress", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: progress})
			})
		} else {
			body, err = cfg.Executor.Call(ctx, c.Name, args)
		}
		if err != nil {
			isErr = true
			if len(body) > 0 && json.Valid(body) {
				result = body
			} else {
				cat := harness.ClassifyError("worker_error", err.Error())
				result = errResultWithCategory("worker_error", err.Error(), cat)
			}
		} else {
			result = body
		}
	}

	if c.Name == "run_python" && !isErr && strings.Contains(string(result), "Mean of empty slice") {
		if s.countPriorEmptySliceWarnings() >= 1 {
			msg := "run_python 连续出现 RuntimeWarning: Mean of empty slice（常见原因：eeg.load_signal 返回 [C, N]，第 0 维为通道、第 1 维为采样点，误按 axis=0 切分或转置）；请先打印 data.shape 修正维度，或改用内置 segment_signal + extract_features。"
			result = errResultWithCategory("empty_slice_warning", msg, harness.ErrCatExecutionFailed)
			isErr = true
		}
	}
	presentation := result
	if cfg.Hooks.AfterTool != nil {
		result, isErr = cfg.Hooks.AfterTool(ctx, s, c, result, isErr)
	} else if !cfg.DisableEvidenceLedger {
		// Ensure ledger capture even when custom/minimal test Hooks omit AfterTool.
		env, nodes, stripped := harness.ExtractAndStripEvidence(c.Name, c.Args, result, isErr)
		result = stripped
		rec := harness.EvidenceRecord{
			RunSeq:           s.CurrentRunSeq(),
			Turn:             s.Turn,
			CallID:           c.ID,
			ToolName:         c.Name,
			CanonicalArgsSHA: harness.CanonicalArgsDigest(c.Args),
			Succeeded:        !isErr,
		}
		if env != nil {
			rec.Lineage = env.Lineage
			rec.Coverage = env.Coverage
			rec.Channels = env.Channels
			rec.EffectiveParams = env.EffectiveParams
			rec.Integrity = env.Integrity
		}
		if isErr {
			_, code, cat, msg := harness.ParseErrorPayload(string(result))
			rec.ErrorCode, rec.ErrorCategory, rec.ErrorMessage, rec.ErrorFingerprint = code, cat, firstLine(msg, 180), harness.ErrorFingerprint(c.Name, code, msg)
		}
		s.EvidenceLedger().Append(rec, nodes)
	}
	if isErr {
		result = escalateRepeatedToolError(s, c.Name, result)
	} else {
		result = annotateRepeatedSearchResult(s, c.Name, result)
	}
	if isErr && !toolDef.PartialResultOnError {
		presentation = result
	}
	emit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: presentation, IsError: isErr})
	if !isErr || toolDef.PartialResultOnError {
		var out struct {
			Artifact  json.RawMessage   `json:"artifact"`
			Artifacts []json.RawMessage `json:"artifacts"`
		}
		if json.Unmarshal(presentation, &out) == nil {
			if len(out.Artifact) > 2 {
				emit(Event{Type: "artifact_ready", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: out.Artifact})
			}
			for _, a := range out.Artifacts {
				if len(a) > 2 {
					emit(Event{Type: "artifact_ready", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: a})
				}
			}
		}
	}
	return result, isErr
}

func withSession(args json.RawMessage, sessionID string) json.RawMessage {
	if sessionID == "" {
		return args
	}
	var m map[string]json.RawMessage
	if json.Unmarshal(args, &m) != nil {
		return args
	}
	if m == nil {
		m = map[string]json.RawMessage{}
	}
	m["_session_id"], _ = json.Marshal(sessionID)
	out, err := json.Marshal(m)
	if err != nil {
		return args
	}
	return out
}

func errResult(code, msg string) json.RawMessage {
	return harness.BuildErrorResult(code, msg, harness.ClassifyError(code, msg))
}

func errResultWithCategory(code, msg string, cat harness.ErrorCategory) json.RawMessage {
	return harness.BuildErrorResult(code, msg, cat)
}

func firstLine(s string, max int) string {
	s = strings.TrimSpace(strings.SplitN(s, "\n", 2)[0])
	r := []rune(s)
	if len(r) > max {
		return string(r[:max]) + "…"
	}
	return s
}

func startMessage(emit func(Event)) (string, func(Event)) {
	id := fmt.Sprintf("msg_%d", time.Now().UnixNano())
	messageEmit := func(event Event) {
		event.MessageID = id
		emit(event)
	}
	messageEmit(Event{Type: "message_started", Timestamp: time.Now(), Phase: "pending"})
	return id, messageEmit
}

func clearTransientReasoning(s *Session) {
	for i := range s.Messages {
		s.Messages[i].Reasoning = ""
	}
}

func streamTurn(ctx context.Context, c *llm.Client, msgs []llm.Message, tools []llm.ToolSpec, emit func(Event)) (string, []ToolCall, *llm.Usage, error) {
	text, _, calls, usage, err := streamTurnWithReasoning(ctx, c, msgs, tools, emit)
	return text, calls, usage, err
}

func streamTurnWithReasoning(ctx context.Context, c *llm.Client, msgs []llm.Message, tools []llm.ToolSpec, emit func(Event)) (string, string, []ToolCall, *llm.Usage, error) {
	ch := make(chan llm.Event, 64)
	go c.Stream(ctx, msgs, tools, ch)
	var text strings.Builder
	var reasoning strings.Builder
	type partial struct {
		id, name  string
		args      strings.Builder
		announced bool
	}
	parts := map[int]*partial{}
	var order []int
	var usage *llm.Usage
	var finishReason string
	thinking := false
	for ev := range ch {
		switch ev.Type {
		case "text_delta":
			text.WriteString(ev.Text)
			emit(Event{Type: "message_delta", Timestamp: time.Now(), Text: ev.Text})
		case "reasoning_delta":
			if !thinking {
				thinking = true
				emit(Event{Type: "model_activity", Timestamp: time.Now(), Phase: "thinking"})
			}
			reasoning.WriteString(ev.Text)
			emit(Event{Type: "reasoning_delta", Timestamp: time.Now(), Text: ev.Text})
		case "tool_call_delta":
			if len(order) == 0 {
				emit(Event{Type: "message_phase", Timestamp: time.Now(), Phase: "commentary"})
			}
			p, ok := parts[ev.Index]
			if !ok {
				p = &partial{}
				parts[ev.Index] = p
				order = append(order, ev.Index)
			}
			if ev.ID != "" {
				p.id = ev.ID
			}
			if ev.Name != "" {
				p.name = ev.Name
			}
			p.args.WriteString(ev.Args)
			if !p.announced && p.id != "" && p.name != "" {
				p.announced = true
				emit(Event{Type: "tool_call_started", Timestamp: time.Now(), ToolCallID: p.id, ToolName: p.name})
			}
		case "error":
			return text.String(), reasoning.String(), nil, usage, ev.Err
		case "done":
			usage = ev.Usage
			finishReason = ev.FinishReason
		}
	}
	var calls []ToolCall
	for i, idx := range order {
		p := parts[idx]
		id := p.id
		if id == "" {
			id = fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), i)
		}
		args := strings.TrimSpace(p.args.String())
		if args == "" {
			args = "{}"
		}
		argumentsError := llm.ToolArgumentsError(json.RawMessage(args))
		if finishReason == "length" {
			argumentsError = "本轮工具调用达到模型输出长度上限，调用未执行。请缩短参数；长脚本分段保存后执行，再重新生成完整调用。"
		}
		calls = append(calls, ToolCall{ID: id, Name: p.name, Args: json.RawMessage(args), ArgumentsError: argumentsError})
	}
	if finishReason == "length" && len(calls) == 0 {
		return text.String(), reasoning.String(), nil, usage, llm.ErrOutputLimit
	}
	if len(calls) == 0 && strings.TrimSpace(text.String()) == "" {
		return "", reasoning.String(), nil, usage, fmt.Errorf("模型结束了请求，但没有返回回答或工具调用，请重试")
	}
	return text.String(), reasoning.String(), calls, usage, nil
}

func isParallelSafeBatch(all map[string]contracts.ToolDefinition, calls []ToolCall, maxTools int, pending *InputRequest) bool {
	if pending != nil || len(calls) <= 1 || len(calls) > maxTools {
		return false
	}
	for _, c := range calls {
		if c.ArgumentsError != "" {
			return false
		}
		def, ok := resolvedToolDef(all, c.Name)
		if !ok || def.ExecutionMode != "readonly_parallel" {
			return false
		}
	}
	return true
}

func executeParallelReadonlyBatch(ctx context.Context, cfg Config, s *Session, calls []ToolCall, messageEmit, rootEmit func(Event)) {
	type outcome struct {
		shortCircuit bool
		result       json.RawMessage
		isErr        bool
	}
	preparedCalls := append([]ToolCall(nil), calls...)
	outcomes := make([]outcome, len(preparedCalls))
	var wg sync.WaitGroup

	for i, c := range preparedCalls {
		if count, cat, last := s.identicalFailures(c); count >= maxIdenticalFailures || (count >= 1 && cat == harness.ErrCatDomainInfeasible) {
			if cat == "" {
				cat = harness.ErrCatInvalidArgs
			}
			messageEmit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
			outcomes[i] = outcome{
				shortCircuit: true,
				result:       errResultWithCategory("repeated_failure", fmt.Sprintf("%s 已用完全相同的参数在本次请求中失败 %d 次，此次未执行。上次错误：%s。重复调用不会得到不同结果：按错误修改参数、换用其他工具或方法，确实无法完成时向用户说明原因。", c.Name, count, last), cat),
				isErr:        true,
			}
			continue
		}
		if scount, ids := s.identicalSuccesses(c); scount >= 1 {
			res, isE := repeatedSuccessPayload(c.Name, scount, ids)
			messageEmit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
			outcomes[i] = outcome{shortCircuit: true, result: res, isErr: isE}
			continue
		}
		if cfg.Hooks.PrepareTool != nil && !cfg.DisablePreflightContract {
			prepared, err := cfg.Hooks.PrepareTool(ctx, s, c)
			if err != nil {
				cat := harness.ClassifyError("bad_plan", err.Error())
				recordGuardFailureInLedger(cfg, s, c, "bad_plan", cat, err.Error())
				messageEmit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
				outcomes[i] = outcome{shortCircuit: true, result: errResultWithCategory("bad_plan", err.Error(), cat), isErr: true}
				continue
			}
			c = prepared
			preparedCalls[i] = c
		}
		messageEmit(Event{Type: "tool_execution_start", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Args: c.Args})
		if cfg.Hooks.BeforeTool != nil {
			if blocked, reason := cfg.Hooks.BeforeTool(ctx, s, c); blocked {
				cat := harness.ClassifyError("blocked", reason)
				recordGuardFailureInLedger(cfg, s, c, "blocked", cat, reason)
				outcomes[i] = outcome{shortCircuit: true, result: errResultWithCategory("blocked", reason, cat), isErr: true}
				continue
			}
		}
		if _, ok := cfg.AllTools[c.Name]; !ok || cfg.Executor == nil {
			outcomes[i] = outcome{shortCircuit: true, result: errResultWithCategory("unknown_tool", "tool not visible or not registered: "+c.Name, harness.ErrCatPrecondition), isErr: true}
			continue
		}
		args := withSession(c.Args, s.ID)
		if s.WorkspaceID != "" {
			var input map[string]json.RawMessage
			if json.Unmarshal(args, &input) == nil && input != nil {
				input["_workspace_id"], _ = json.Marshal(s.WorkspaceID)
				args, _ = json.Marshal(input)
			}
		}
		wg.Add(1)
		go func(idx int, toolName string, toolArgs json.RawMessage) {
			defer wg.Done()
			body, err := cfg.Executor.Call(ctx, toolName, toolArgs)
			if err != nil {
				if len(body) > 0 && json.Valid(body) {
					outcomes[idx] = outcome{result: body, isErr: true}
				} else {
					cat := harness.ClassifyError("worker_error", err.Error())
					outcomes[idx] = outcome{result: errResultWithCategory("worker_error", err.Error(), cat), isErr: true}
				}
				return
			}
			outcomes[idx] = outcome{result: body, isErr: false}
		}(i, c.Name, args)
	}
	wg.Wait()

	for i, c := range preparedCalls {
		out := outcomes[i]
		result, isErr := out.result, out.isErr
		if ctx.Err() != nil && !out.shortCircuit {
			s.Messages = append(s.Messages, llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Name, Content: string(errResult("stopped", "用户已停止执行"))})
			continue
		}
		presentation := result
		if !out.shortCircuit && cfg.Hooks.AfterTool != nil {
			result, isErr = cfg.Hooks.AfterTool(ctx, s, c, result, isErr)
		}
		if !isErr {
			result = annotateRepeatedSearchResult(s, c.Name, result)
		}
		if isErr {
			result = escalateRepeatedToolError(s, c.Name, result)
			presentation = result
			s.ToolErrors++
		}
		messageEmit(Event{Type: "tool_execution_end", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: presentation, IsError: isErr})
		if !isErr {
			var art struct {
				Artifact  json.RawMessage   `json:"artifact"`
				Artifacts []json.RawMessage `json:"artifacts"`
			}
			if json.Unmarshal(presentation, &art) == nil {
				if len(art.Artifact) > 2 {
					messageEmit(Event{Type: "artifact_ready", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: art.Artifact})
				}
				for _, a := range art.Artifacts {
					if len(a) > 2 {
						messageEmit(Event{Type: "artifact_ready", Timestamp: time.Now(), ToolCallID: c.ID, ToolName: c.Name, Result: a})
					}
				}
			}
		}
		_ = rootEmit
		s.Messages = append(s.Messages, llm.Message{
			Role:             "tool",
			ToolCallID:       c.ID,
			Name:             c.Name,
			Content:          string(result),
			ToolPresentation: deliveryPresentation(presentation),
		})
	}
}
