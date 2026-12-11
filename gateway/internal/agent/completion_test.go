package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/harness"
	"eegagent/gateway/internal/llm"
)

func toolCallChunk(t *testing.T, id, name string, args any) string {
	t.Helper()
	raw, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
		map[string]any{"index": 0, "id": id, "function": map[string]any{"name": name, "arguments": string(raw)}}}}}}})
	return string(body)
}

func textChunk(text string) string {
	body, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": text}}}})
	return string(body)
}

func planArgs(statuses ...string) map[string]any {
	steps := []map[string]string{}
	for i, status := range statuses {
		step := map[string]string{"step": []string{"计算 O1/O2 alpha 功率", "导出 CSV 与趋势图"}[i], "status": status}
		if status == "blocked" || status == "cancelled" {
			step["note"] = "缺少视频"
		}
		steps = append(steps, step)
	}
	return map[string]any{"plan": steps}
}

func TestPlanValidationKeepsOneActiveStepAndExplainsClosedGaps(t *testing.T) {
	for _, test := range []struct {
		args   string
		reason string
	}{
		{`{"plan":[]}`, "1–12"},
		{`{"plan":[{"step":"a","status":"in_progress"},{"step":"b","status":"in_progress"}]}`, "最多一个"},
		{`{"plan":[{"step":"a","status":"blocked"}]}`, "note"},
		{`{"plan":[{"step":"a","status":"done"}]}`, "状态"},
		{`{"plan":[{"step":" ","status":"pending"}]}`, "缺少内容"},
	} {
		if _, err := parsePlan(json.RawMessage(test.args)); err == nil || !strings.Contains(err.Error(), test.reason) {
			t.Fatalf("%s: %v", test.args, err)
		}
	}
	steps, err := parsePlan(json.RawMessage(`{"plan":[{"step":"a","status":"completed"},{"step":"b","status":"cancelled","note":"用户改变范围"}]}`))
	if err != nil || len(openSteps(steps)) != 0 {
		t.Fatal(steps, err)
	}
}

func TestOpenPlanReturnsCandidateAnswerUntilStepsAreClosed(t *testing.T) {
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "p1", "update_plan", planArgs("in_progress", "pending"))),
		sse(textChunk("已完成分析。")),
		sse(toolCallChunk(t, "p2", "update_plan", planArgs("completed", "blocked"))),
		sse(textChunk("alpha 功率已算完；趋势图因缺少视频未生成。")),
	})
	cfg := Config{LLM: c, Executor: &fakeExec{}, AllTools: map[string]contracts.ToolDefinition{},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(2)}}
	s := &Session{ID: "t", Mode: contracts.ModeReadonly}
	var events []Event
	final, err := Run(context.Background(), cfg, s, "计算 alpha 功率并导出", func(e Event) { events = append(events, e) })
	if err != nil {
		t.Fatal(err)
	}
	if final != "alpha 功率已算完；趋势图因缺少视频未生成。" {
		t.Fatalf("final=%q", final)
	}
	reflections := 0
	for _, message := range s.Messages {
		if message.Role == "user" && strings.HasPrefix(message.Content, "<reflection>") {
			reflections++
			if !strings.Contains(message.Content, "计算 O1/O2 alpha 功率（in_progress）") || !strings.Contains(message.Content, "导出 CSV 与趋势图（pending）") {
				t.Fatalf("reflection does not name the open steps: %s", message.Content)
			}
		}
	}
	if reflections != 1 || s.Plan[0].Status != "completed" || s.Plan[1].Status != "blocked" {
		t.Fatalf("reflections=%d plan=%+v", reflections, s.Plan)
	}
	created := 0
	for _, event := range events {
		if event.Type == "reflection_created" {
			created++
		}
	}
	if created != 1 {
		t.Fatalf("reflection events=%d", created)
	}
}

func TestCompletionCheckStopsAfterItsBudget(t *testing.T) {
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "p1", "update_plan", planArgs("in_progress"))),
		sse(textChunk("第一版回答。")),
		sse(textChunk("第二版回答。")),
	})
	cfg := Config{LLM: c, Executor: &fakeExec{}, AllTools: map[string]contracts.ToolDefinition{},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(1)}}
	s := &Session{ID: "t", Mode: contracts.ModeReadonly}
	final, err := Run(context.Background(), cfg, s, "分析", func(Event) {})
	if err != nil || final != "第二版回答。" {
		t.Fatalf("final=%q err=%v", final, err)
	}
}

func TestCompletionCheckFlagsOnlyIdentifiersAbsentFromTheSession(t *testing.T) {
	s := &Session{
		Manifests: []*contracts.Manifest{{ManifestID: "sig_0a1b2c3d"}},
		Artifacts: []json.RawMessage{json.RawMessage(`{"artifact_id":"art_aaaaaa111111"}`)},
		Sources:   map[string]json.RawMessage{"k_cccccc333333": json.RawMessage(`{}`)},
		Messages:  []llm.Message{{Role: "tool", Content: `{"artifact":{"artifact_id":"art_dddddd444444"}}`}, {Role: "assistant", Content: "见 art_eeeeee555555"}},
		runSeq:    1,
	}
	answer := "图 ![功率](artifact://art_aaaaaa111111)，表 art_dddddd444444，记录 sig_0a1b2c3d，依据 [k_cccccc333333]，另见 art_bbbbbb222222 与 art_eeeeee555555。"
	cont, injected := CompletionCheck(2)(context.Background(), s, answer)
	if !cont || !strings.Contains(injected, "art_bbbbbb222222") || !strings.Contains(injected, "art_eeeeee555555") {
		t.Fatalf("cont=%v injected=%s", cont, injected)
	}
	for _, real := range []string{"art_aaaaaa111111", "art_dddddd444444", "sig_0a1b2c3d", "k_cccccc333333"} {
		if strings.Contains(injected, real) {
			t.Fatalf("existing identifier reported as unknown: %s", real)
		}
	}
	s.Messages = append(s.Messages, llm.Message{Role: "user", Content: "<reflection>\n" + injected + "\n</reflection>"})
	if cont, again := CompletionCheck(2)(context.Background(), s, "仍然引用 art_bbbbbb222222。"); !cont || !strings.Contains(again, "art_bbbbbb222222") {
		t.Fatalf("an identifier quoted by the reflection became known: %v %s", cont, again)
	}
	if cont, _ := CompletionCheck(2)(context.Background(), &Session{runSeq: 1}, "交付完成，没有引用编号。"); cont {
		t.Fatal("a clean answer must not be sent back")
	}
}

func TestEarlierRequestPlanDoesNotHoldANewRequestOpen(t *testing.T) {
	s := &Session{Plan: []PlanStep{{Step: "旧任务", Status: "pending"}}, planRun: 1, runSeq: 2}
	if cont, _ := CompletionCheck(2)(context.Background(), s, "你好，这是新的问题的回答。"); cont {
		t.Fatal("a plan from an earlier request must not force continuation")
	}
	if planContext(s) != "" {
		t.Fatal("stale plan should not be injected into the current request")
	}
	s.planRun = 2
	if !strings.Contains(planContext(s), "[pending] 旧任务") {
		t.Fatal(planContext(s))
	}
}

func TestPlanToolIsVisibleInEveryToolInterface(t *testing.T) {
	cfg := Config{AllTools: map[string]contracts.ToolDefinition{}}
	found := false
	for _, spec := range visibleToolSpecs(cfg, &Session{}) {
		found = found || spec.Function.Name == "update_plan"
	}
	if !found {
		t.Fatal("update_plan missing from tool specs")
	}
}

func TestCompletionCheckCatchesPlaceholderAndSuffixedArtifactLinks(t *testing.T) {
	s := &Session{Messages: []llm.Message{{Role: "tool", Content: `{"artifact":{"id":"art_fdca2a977b2c"}}`}}}
	for _, answer := range []string{
		"![功率谱](artifact://art_80e85f59_psd)",
		"![功率谱](artifact://art_...)",
	} {
		if unknown := s.unknownReferences(answer); len(unknown) == 0 {
			t.Fatalf("fabricated link was accepted: %s", answer)
		}
	}
	if unknown := s.unknownReferences("![功率谱](artifact://art_fdca2a977b2c)"); len(unknown) != 0 {
		t.Fatalf("a real artifact link was rejected: %v", unknown)
	}
}

func TestCompletionCheckReturnsAnnouncedButUnexecutedWork(t *testing.T) {
	check := CompletionCheck(2)
	s := &Session{Messages: []llm.Message{{Role: "user", Content: "画一下功率谱"}}}
	s.runStart = 0
	if cont, reason := check(context.Background(), s, "主要是 alpha 节律。我先绘制全段功率谱确认主峰。"); !cont || !strings.Contains(reason, "尚未调用任何工具") {
		t.Fatalf("an announced but unexecuted step ended the run: %v %q", cont, reason)
	}
	done := &Session{Messages: []llm.Message{{Role: "user", Content: "画一下功率谱"}, {Role: "tool", Content: `{"status":"ok"}`}}}
	if cont, _ := check(context.Background(), done, "我先绘制了功率谱，主峰在 11 Hz。"); cont {
		t.Fatal("a run that executed tools was sent back for wording alone")
	}
	refusal := &Session{Messages: []llm.Message{{Role: "user", Content: "算一下左右额叶 alpha 不对称"}}}
	if cont, _ := check(context.Background(), refusal, "无法计算：通道名为 ch1–ch8。请提供电极映射。收到映射后，我将用 8–13 Hz 计算 ln(P_右) − ln(P_左)。"); cont {
		t.Fatal("a refusal with a conditional follow-up plan was sent back as unexecuted work")
	}
	answer := &Session{Messages: []llm.Message{{Role: "user", Content: "FAA 怎么算？"}}}
	if cont, _ := check(context.Background(), answer, "FAA = ln(右 α) − ln(左 α)。"); cont {
		t.Fatal("a direct knowledge answer without tools was sent back")
	}
}

func TestIdenticalFailingCallsStopBeingReexecuted(t *testing.T) {
	failed := `{"status":"error","error":{"code":"missing_argument","message":"缺少 manifest_id"}}`
	call := func(id, args string) llm.ToolCall {
		c := llm.ToolCall{ID: id}
		c.Function.Name, c.Function.Arguments = "analyze_signal", args
		return c
	}
	s := &Session{Messages: []llm.Message{
		{Role: "assistant", ToolCalls: []llm.ToolCall{call("a", `{"end_s":12}`)}},
		{Role: "tool", ToolCallID: "a", Content: failed},
		{Role: "assistant", ToolCalls: []llm.ToolCall{call("b", `{ "end_s": 12 }`)}},
		{Role: "tool", ToolCallID: "b", Content: failed},
	}}
	executed := false
	cfg := Config{Hooks: Hooks{BeforeTool: func(context.Context, *Session, ToolCall) (bool, string) { executed = true; return false, "" }}}
	result, isErr := executeOne(context.Background(), cfg, s, ToolCall{ID: "c", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}, func(Event) {})
	if !isErr || executed || !strings.Contains(string(result), "repeated_failure") || !strings.Contains(string(result), "缺少 manifest_id") {
		t.Fatalf("a third identical failing call was executed or lost the last error: %s", result)
	}
	s.Messages = append(s.Messages,
		llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{call("c", `{"end_s":12}`)}},
		llm.Message{Role: "tool", ToolCallID: "c", Content: string(result)})
	if count, _, last := s.identicalFailures(ToolCall{ID: "z", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}); count != 3 || last != "缺少 manifest_id" {
		t.Fatalf("guard refusals must count but not nest their own message: %d %q", count, last)
	}
	if count, _, _ := s.identicalFailures(ToolCall{ID: "d", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12,"manifest_id":"sig_123456"}`)}); count != 0 {
		t.Fatal("a corrected call was treated as a repeat")
	}
	s.runStart = len(s.Messages)
	if count, _, _ := s.identicalFailures(ToolCall{ID: "e", Name: "analyze_signal", Args: json.RawMessage(`{"end_s":12}`)}); count != 0 {
		t.Fatal("failures from an earlier request blocked a new request")
	}
}

func TestBareHouBugFixedAndSoftWarningsCapAtOneBlock(t *testing.T) {
	if !announcesUnexecutedWork("接下来我将对滤波后的信号计算功率谱并导出。") {
		t.Fatal("bare '后' in '滤波后的信号' falsely exempted an unexecuted action")
	}
	if !announcesUnexecutedWork("计划：对 seg_e.npy 的前半段和后半段生成窗口表，用 Welch PSD 计算功率。\n主要发现：Oz (diff=+0.42)。") {
		t.Fatal("self-staged '计划：...' header without tool_calls was not detected")
	}
	if !promisesMidRunContinuation("重参考后的数组维度不一致，下一步我将重新计算各通道均值。") {
		t.Fatal("bare '后' in '重参考后' falsely exempted mid-run continuation")
	}
	if announcesUnexecutedWork("收到您的通道映射表后，我将计算左右额叶不对称指标。") {
		t.Fatal("genuine wait-on-user conditional clause should be exempted")
	}

	// Mid-run continuation after a tool succeeded is a SoftWarning capped at 1 block.
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "c1", "inspect_record", map[string]any{})),
		sse(textChunk("下一步我将继续输出汇总说明。")),
		sse(textChunk("下一步我将继续输出汇总说明。")),
	})
	cfg := Config{
		LLM: c, Executor: &fakeExec{},
		AllTools: map[string]contracts.ToolDefinition{"inspect_record": {Name: "inspect_record"}},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(3)},
	}
	s := &Session{ID: "ses_soft", Mode: contracts.ModeReadonly}
	final, err := Run(context.Background(), cfg, s, "分析", func(Event) {})
	if err != nil || final == "" || s.StopState.TotalStopBlocks != 1 {
		t.Fatalf("soft warning must block at most once and allow re-entry: blocks=%d err=%v", s.StopState.TotalStopBlocks, err)
	}
}

func TestTrailingUnrecoveredFailureBlocksFabricatedSuccessAfterEarlierToolSucceeded(t *testing.T) {
	step := 0
	exec := errSeqExec{fn: func(name string) (json.RawMessage, error) {
		step++
		if name == "segment_signal" {
			return json.RawMessage(`{"status":"ok","artifact":{"artifact_id":"art_112233aa","kind":"windows"}}`), nil
		}
		if step == 2 {
			return json.RawMessage(`{"status":"error","error":{"code":"ValueError","message":"too many values to unpack (expected 3)"}}`), context.DeadlineExceeded
		}
		return json.RawMessage(`{"status":"ok","artifact":{"artifact_id":"art_445566bb","kind":"features"}}`), nil
	}}
	c := fakeLLM(t, []string{
		sse(toolCallChunk(t, "t1", "segment_signal", map[string]any{"source_id": "sig_123456"})),
		sse(toolCallChunk(t, "t2", "run_python", map[string]any{"code": "a,b,c = eeg.load_windows('art_112233aa')"})),
		sse(textChunk("各通道逐窗特征提取已完成，Fp1 alpha 均值为 12.34。")), // Fabricates success after trailing run_python failure!
		sse(toolCallChunk(t, "t3", "extract_features", map[string]any{"windows_id": "art_112233aa"})),
		sse(textChunk("已改用 extract_features 成功提取特征，产物为 art_445566bb。")),
	})
	cfg := Config{
		LLM: c, Executor: exec,
		AllTools: map[string]contracts.ToolDefinition{
			"segment_signal":   {Name: "segment_signal"},
			"run_python":       {Name: "run_python"},
			"extract_features": {Name: "extract_features"},
		},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(2)},
	}
	s := &Session{ID: "ses_trailing_fail", Mode: contracts.ModeReadonly}
	final, err := Run(context.Background(), cfg, s, "提取特征", func(Event) {})
	if err != nil || step != 3 || !strings.Contains(final, "art_445566bb") {
		t.Fatalf("trailing failure was not caught or recovery failed: step=%d final=%q err=%v", step, final, err)
	}
}

type errSeqExec struct {
	fn func(name string) (json.RawMessage, error)
}

func (e errSeqExec) Call(_ context.Context, name string, _ json.RawMessage) (json.RawMessage, error) {
	return e.fn(name)
}

func TestHardViolationsFailUnresolvedWhenBudgetExhaustedAndCatchUnmentionedCorruptedPayloads(t *testing.T) {
	// 1. Fabricated unknown reference fails hard instead of silently passing after budget exhaustion.
	c := fakeLLM(t, []string{
		sse(textChunk("结果见 ![图](artifact://art_deadbeef9999)。")),
		sse(textChunk("结果仍见 ![图](artifact://art_deadbeef9999)。")),
	})
	cfg := Config{
		LLM: c, Executor: &fakeExec{}, AllTools: map[string]contracts.ToolDefinition{},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(1)},
	}
	s := &Session{ID: "ses_hard_ref", Mode: contracts.ModeReadonly}
	_, err := Run(context.Background(), cfg, s, "画图", func(Event) {})
	if err == nil || !strings.Contains(err.Error(), "completion_validation_failed") {
		t.Fatalf("unresolved fabricated artifact_id silently passed as final_answer: %v", err)
	}
	if s.Messages[len(s.Messages)-1].Phase != "rejected" {
		t.Fatalf("failed candidate must be rejected rather than published as a partial answer, got %q", s.Messages[len(s.Messages)-1].Phase)
	}

	// 2. Corrupted payload (AllFinite=false or NullNumericCount>0) blocks delivery even when prose omits art_id,
	//    and succeeds cleanly once overwritten by a valid recomputed file.
	badScriptResp := json.RawMessage(`{
		"status":"ok",
		"artifact":{"artifact_id":"art_bad00001","kind":"table","uri":"diff.json","summary":{"inspection":{"finite":true,"null_numeric_count":2}}},
		"execution_evidence":{
			"tool":"run_python","succeeded":true,
			"lineage":{"produced_artifact_ids":["art_bad00001"]},
			"integrity":{"all_finite":false,"null_numeric_count":2,"checked_files":[{"path":"diff.json","artifact_id":"art_bad00001","ext":"json","finite":false,"null_numeric_count":2}]}
		}
	}`)
	goodScriptResp := json.RawMessage(`{
		"status":"ok",
		"artifact":{"artifact_id":"art_ace00002","kind":"table","uri":"diff.json","summary":{"inspection":{"finite":true,"null_numeric_count":0}}},
		"execution_evidence":{
			"tool":"run_python","succeeded":true,
			"lineage":{"produced_artifact_ids":["art_ace00002"]},
			"integrity":{"all_finite":true,"null_numeric_count":0,"checked_files":[{"path":"diff.json","artifact_id":"art_ace00002","ext":"json","finite":true,"null_numeric_count":0}]}
		}
	}`)
	callIdx := 0
	seqExec := sequentialExec{fn: func() json.RawMessage {
		callIdx++
		if callIdx == 1 {
			return badScriptResp
		}
		return goodScriptResp
	}}
	c2 := fakeLLM(t, []string{
		sse(toolCallChunk(t, "s1", "run_python", map[string]any{"code": "bad()"})),
		sse(textChunk("跨试次差值计算已完成，数值正常。")), // Intentionally omits art_bad00001!
		sse(toolCallChunk(t, "s2", "run_python", map[string]any{"code": "fixed()"})),
		sse(textChunk("已修复切片计算并重新生成有效结果 art_ace00002。")),
	})
	cfg2 := Config{
		LLM: c2, Executor: seqExec,
		AllTools: map[string]contracts.ToolDefinition{"run_python": {Name: "run_python"}},
		SystemFn: func(*Session) string { return "SYS" }, FileCtxFn: func(*Session) string { return "CTX" },
		Hooks: Hooks{FinishTurn: CompletionCheck(2)},
	}
	s2 := &Session{ID: "ses_nan_repair", Mode: contracts.ModeReadonly}
	final2, err2 := Run(context.Background(), cfg2, s2, "计算跨试次差异", func(Event) {})
	if err2 != nil || !strings.Contains(final2, "art_ace00002") || callIdx != 2 {
		t.Fatalf("unmentioned corrupted payload was not caught or repair failed: calls=%d final=%q err=%v", callIdx, final2, err2)
	}
}

type sequentialExec struct {
	fn func() json.RawMessage
}

func (e sequentialExec) Call(context.Context, string, json.RawMessage) (json.RawMessage, error) {
	return e.fn(), nil
}

func TestNormalizedErrorFingerprintEscalatesAcrossChangingLineNumbers(t *testing.T) {
	fp1 := harness.ErrorFingerprint("run_python", "ValueError", "File \"/scratch/run_001.py\", line 14: shapes (32,100) and (30,100) not aligned at 0x7f8a1234")
	fp2 := harness.ErrorFingerprint("run_python", "ValueError", "File \"/scratch/run_002.py\", line 29: shapes (32,100) and (30,100) not aligned at 0x7f9b9999")
	if fp1 != fp2 {
		t.Fatalf("volatile script names/lines produced different fingerprints: %s vs %s", fp1, fp2)
	}
	s := &Session{Messages: []llm.Message{
		{Role: "tool", Name: "run_python", Content: `{"status":"error","error":{"code":"ValueError","message":"File run_001.py, line 14: bad shape"}}`},
	}}
	escalated := escalateRepeatedToolError(s, "run_python", json.RawMessage(`{"status":"error","error":{"code":"ValueError","message":"File run_002.py, line 38: bad shape"}}`))
	if !strings.Contains(string(escalated), "loop_warning") {
		t.Fatalf("expected loop_warning escalation across shifting line numbers: %s", escalated)
	}
}

func TestUngroundedNumbersDeliveryFilesAndNonFinitePathsFeedback(t *testing.T) {
	// 1. Direct rounding, *100%, Unicode minus, pairwise a±b / a/b, and non-JSON code stripping must pass.
	evidence := []string{
		`{"line_noise_50hz_ratio": 0.49183, "trial_a": 1.30, "trial_b": 2.40}`,
	}
	validAnswer := "```python\nthresh = 0.05\nalpha = 0.01\n```\n工频比为 49.2%，试次 B (2.40) 与试次 A (1.30) 差值为 −1.10，比值为 1.85。"
	if bad := harness.UngroundedNumbers(validAnswer, evidence); len(bad) != 0 {
		t.Fatalf("grounded rounding/percentage/algebraic numbers were falsely flagged: %v", bad)
	}

	// 2. T05/T07 failure mode: only segment_signal ran, model fabricates >=2 decimals + fake CSV filename -> HardViolation!
	s := &Session{
		Manifests: []*contracts.Manifest{{ManifestID: "sig_123456", Modality: "eeg", OriginalName: "raw.npy"}},
		Messages: []llm.Message{
			{Role: "user", Content: "提取特征并导出 CSV"},
			{Role: "tool", Name: "segment_signal", Content: `{"status":"ok","artifact":{"artifact_id":"art_111111aa","kind":"windows","uri":"win.json"}}`},
		},
		runSeq: 1,
	}
	check := CompletionCheck(2)
	fabAnswer := "```json\n{\"O1_alpha\": 14.82, \"FC1_ratio\": 0.895, \"file\": \"feat_d_stim_features.csv\"}\n```"
	cont, feedback := check(context.Background(), s, fabAnswer)
	if !cont || !strings.Contains(feedback, "feat_d_stim_features.csv") || !strings.Contains(feedback, "14.82") || !strings.Contains(feedback, "0.895") {
		t.Fatalf("expected both fake CSV and ungrounded decimals to be caught: cont=%v feedback=%s", cont, feedback)
	}

	// 3. Corrupted payload feedback includes non_finite_paths from inspection/integrity.
	sNan := &Session{
		Messages: []llm.Message{
			{Role: "tool", Name: "run_python", Content: `{"status":"ok","artifact":{"artifact_id":"art_998877cc","kind":"report","uri":"faa.json","summary":{"inspection":{"finite":false,"non_finite_paths":["faa_value","pairs.F3_F4"]}}}}`},
		},
		runSeq: 1,
	}
	contNan, fbNan := check(context.Background(), sNan, "结果已保存。")
	if !contNan || !strings.Contains(fbNan, "faa_value") || !strings.Contains(fbNan, "pairs.F3_F4") {
		t.Fatalf("corrupted artifact feedback missing non_finite_paths: %v %s", contNan, fbNan)
	}
}
