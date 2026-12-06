package contracts

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
)

// PreprocessPlanSchema is the native harness interface, not the worker's scientific API.
// A single typed plan avoids asking a model to duplicate a parameter-rich steps array.
const preprocessPlanSchemaBase = `{
 "type":"object","additionalProperties":false,
 "properties":{
  "source_id":{"type":"string","description":"已登记的 sig_… 或 normalized_signal art_…"},
  "user_quote":{"type":"string","description":"原样摘录当前用户描述预处理要求的完整句段，不能引用自己的计划"},
  "operations":{"type":"array","minItems":1,"uniqueItems":true,"items":{"type":"string","enum":["crop","pick_eeg","pick_channels","rereference","notch","bandpass","resample","remove_baseline","normalize"]},"description":"实际操作先后顺序，每种操作最多一次。滤波器几阶不是执行几次。复杂重复操作用科学脚本另行实现"},
  "exact_operations":{"type":"boolean","description":"仅描述操作列表是否完整，不描述参数是否给全。用户说仅做这些/不增加其它处理时 true；参数或阶数可以自行选择仍可为 true。只有用户仅指定部分操作、允许新增操作时 false"},
  "user_operations":{"type":"array","items":{"type":"string"},"description":"exact_operations=false 时，列出用户明确要求的操作；不列你自主增加的操作"},
  "user_fields":{"type":"array","items":{"type":"string","enum":["full_record","output_channels","crop_start_s","crop_end_s","select_channels","reference_method","reference_channel","notch_hz","notch_q","bandpass_low_hz","bandpass_high_hz","bandpass_kind","bandpass_iir_order","zero_phase","resample_hz","baseline_seconds","drop_baseline","normalize_method"]},"description":"必须列出用户原句明确给定的参数字段名，自主选择的参数不列；无明确参数时 []。这里只写字段名，不重复参数值"},
  "full_record":{"type":"boolean","description":"用户明确要求完整原记录时 true"},
  "output_channels":{"type":"array","items":{"type":"string"},"description":"仅用户明确要求最终输出通道与顺序时填写"},
  "crop_start_s":{"type":"number","minimum":0,"description":"crop 纯时间截取起点（秒，不减均值）"},
  "crop_end_s":{"type":"number","minimum":0,"description":"crop 纯时间截取终点（秒，不减均值）"},
  "select_channels":{"type":"array","items":{"type":"string"},"description":"pick_channels 选出的通道，保持用户指定顺序"},
  "reference_method":{"type":"string","enum":["car","channel"],"description":"用户明确要求的重参考；平均参考 car"},
  "reference_channel":{"type":"string"},
  "notch_hz":{"type":"number","description":"notch 陷波中心频率 Hz"},
  "notch_q":{"type":"number","description":"用户明确指定的陷波品质因数 Q；不是滤波阶数，未指定省略"},
  "bandpass_low_hz":{"type":"number","description":"bandpass 下限 Hz，必须和上限同时提供"},
  "bandpass_high_hz":{"type":"number","description":"bandpass 上限 Hz，必须和下限同时提供，不能用默认上限代替用户要求"},
  "bandpass_kind":{"type":"string","enum":["butterworth","fir"],"description":"用户明确要求的算法；Butterworth 与窗函数FIR不同"},
  "bandpass_iir_order":{"type":"integer","minimum":1,"description":"仅用户明确指定的 Butterworth 阶数。用户让你选择阶数时省略此字段"},
  "chosen_iir_order":{"type":"integer","minimum":1,"description":"可选自主选择值：仅在用户未指定阶数时使用，不写入用户硬约束；省略则使用工具默认值"},
  "zero_phase":{"type":"boolean","enum":[true],"description":"用户明确要求零相位时 true，未指定省略"},
  "resample_hz":{"type":"number","description":"resample 的目标采样率 Hz"},
  "baseline_seconds":{"type":"number"},"drop_baseline":{"type":"boolean"},
  "normalize_method":{"type":"string","enum":["zscore","minmax"]}
 },
 "required":["source_id","user_quote","operations","exact_operations","user_fields"]
}`

var PreprocessPlanSchema = buildPreprocessPlanSchema()

// PreprocessPlanDescription is shared by the function definition and the system-prompt tool list.
const PreprocessPlanDescription = "从单份结构化计划编译并执行 EEG 预处理，不重复填写 steps/requirements 或参数名列表。根层科学参数只填用户明确要求，自主选择放 chosen，每个值只填一次。operations 列顺序，bandpass_iir_order 是滤波器阶数，不是执行次数。必须回答 full_record。系统保存约束并核对真实存盘产物，返回 preprocess_verification。"

func buildPreprocessPlanSchema() string {
	var schema map[string]any
	_ = json.Unmarshal([]byte(preprocessPlanSchemaBase), &schema)
	properties := schema["properties"].(map[string]any)
	delete(properties, "user_fields")
	choices := map[string]any{}
	for name, definition := range properties {
		if preprocessingOwner(name) != "" && name != "chosen_iir_order" && name != "zero_phase" {
			copyBytes, _ := json.Marshal(definition)
			var choice map[string]any
			_ = json.Unmarshal(copyBytes, &choice)
			delete(choice, "description")
			choices[name] = choice
		}
	}
	properties["chosen"] = map[string]any{
		"type": "object", "properties": choices, "additionalProperties": false,
		"description": "你自主选择的参数放这里；根层科学参数只填用户明确要求。每个值只填写一次，不能同时出现在根层和 chosen 中。",
	}
	schema["description"] = "单份预处理计划：根层科学参数仅填用户明确要求，自主选择放 chosen（或 chosen_iir_order）；不得重复参数。"
	schema["required"] = []string{"source_id", "user_quote", "operations", "exact_operations", "full_record"}
	body, _ := json.Marshal(schema)
	return string(body)
}

type preprocessingPlan struct {
	SourceID         string   `json:"source_id"`
	UserQuote        string   `json:"user_quote"`
	Operations       []string `json:"operations"`
	ExactOperations  bool     `json:"exact_operations"`
	UserOperations   []string `json:"user_operations"`
	UserFields       []string `json:"-"`
	FullRecord       bool     `json:"full_record"`
	OutputChannels   []string `json:"output_channels"`
	CropStartS       *float64 `json:"crop_start_s"`
	CropEndS         *float64 `json:"crop_end_s"`
	SelectChannels   []string `json:"select_channels"`
	ReferenceMethod  string   `json:"reference_method"`
	ReferenceChannel string   `json:"reference_channel"`
	NotchHz          *float64 `json:"notch_hz"`
	NotchQ           *float64 `json:"notch_q"`
	LowHz            *float64 `json:"bandpass_low_hz"`
	HighHz           *float64 `json:"bandpass_high_hz"`
	Kind             string   `json:"bandpass_kind"`
	RequestedOrder   *int     `json:"bandpass_iir_order"`
	ChosenOrder      *int     `json:"chosen_iir_order"`
	ZeroPhase        *bool    `json:"zero_phase"`
	ResampleHz       *float64 `json:"resample_hz"`
	BaselineSeconds  *float64 `json:"baseline_seconds"`
	DropBaseline     *bool    `json:"drop_baseline"`
	NormalizeMethod  string   `json:"normalize_method"`
}

// CompilePreprocessPlan deterministically creates execution arguments and explicit constraints.
func CompilePreprocessPlan(raw json.RawMessage) (json.RawMessage, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, err
	}
	if _, legacy := fields["steps"]; legacy {
		return nil, fmt.Errorf("原生 preprocess 使用单份计划 operations 和具名参数，不再重复填写 steps/requirements；带通上下限用 bandpass_low_hz、bandpass_high_hz，阶数用 bandpass_iir_order")
	}
	if _, legacy := fields["user_fields"]; legacy {
		return nil, fmt.Errorf("不再重复列 user_fields；根层科学参数表示用户明确要求，自主参数放 chosen，每个值只填写一次")
	}
	if value := string(fields["full_record"]); value != "true" && value != "false" {
		return nil, fmt.Errorf("必须明确填写 full_record：用户要求完整记录时 true，否则 false")
	}
	var explicit []string
	for name := range fields {
		if (preprocessingOwner(name) != "" && name != "chosen_iir_order") || name == "full_record" || name == "output_channels" {
			explicit = append(explicit, name)
		}
	}
	var choices map[string]json.RawMessage
	if body, ok := fields["chosen"]; ok {
		if err := json.Unmarshal(body, &choices); err != nil {
			return nil, err
		}
		delete(fields, "chosen")
	}
	for name, value := range choices {
		if preprocessingOwner(name) == "" || name == "chosen_iir_order" {
			return nil, fmt.Errorf("chosen 不支持参数 %s", name)
		}
		if _, duplicate := fields[name]; duplicate {
			var explicitValue, chosenValue any
			_ = json.Unmarshal(fields[name], &explicitValue)
			_ = json.Unmarshal(value, &chosenValue)
			if reflect.DeepEqual(explicitValue, chosenValue) {
				continue
			}
			return nil, fmt.Errorf("%s 不能同时作为用户要求和自主选择提供不同值，请仅填写一次", name)
		}
		fields[name] = value
	}
	body, _ := json.Marshal(fields)
	var plan preprocessingPlan
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&plan); err != nil {
		return nil, err
	}
	if plan.SourceID == "" || plan.UserQuote == "" || len(plan.Operations) == 0 {
		return nil, fmt.Errorf("需要 source_id、user_quote 和非空 operations")
	}
	plan.UserFields = explicit
	if value := string(fields["exact_operations"]); value != "true" && value != "false" {
		return nil, fmt.Errorf("exact_operations 必须明确填写 true 或 false")
	}
	var steps, required []map[string]any
	seen := map[string]bool{}
	for _, op := range plan.Operations {
		if seen[op] {
			return nil, fmt.Errorf("operations 中 %s 重复；数组表示步骤顺序，Butterworth 阶数用 bandpass_iir_order 表示，不重复执行带通", op)
		}
		seen[op] = true
		step, constraint, err := compilePreprocessingStep(op, plan)
		if err != nil {
			return nil, err
		}
		steps = append(steps, step)
		explicit := map[string]any{"op": op}
		for key, value := range constraint {
			if containsField(plan.UserFields, preprocessingField(op, key)) {
				explicit[key] = value
			}
		}
		if plan.ExactOperations || containsField(plan.UserOperations, op) || len(explicit) > 1 {
			required = append(required, explicit)
		}
	}
	for _, field := range plan.UserFields {
		if field == "chosen_iir_order" {
			return nil, fmt.Errorf("自主选择的 chosen_iir_order 不能写入 user_fields")
		}
		_, supplied := fields[field]
		owner := preprocessingOwner(field)
		if !supplied || string(fields[field]) == "null" || (owner == "" && field != "full_record" && field != "output_channels") {
			return nil, fmt.Errorf("user_fields 中的 %s 不是已提供的科学参数字段", field)
		}
	}
	if seen["remove_baseline"] && plan.DropBaseline != nil && *plan.DropBaseline &&
		(seen["crop"] || (fields["crop_start_s"] != nil && string(fields["crop_start_s"]) != "null") || (fields["crop_end_s"] != nil && string(fields["crop_end_s"]) != "null")) {
		return nil, fmt.Errorf("remove_baseline 已设置 drop_baseline=true（自动减去并丢弃前 baseline_seconds 秒并保留后续刺激段），无需再同时指定 crop / crop_start_s / crop_end_s；请删除 crop 相关参数与操作后重试")
	}
	for field := range fields {
		rawVal := strings.TrimSpace(string(fields[field]))
		if rawVal == "" || rawVal == "null" || rawVal == `""` || rawVal == "[]" {
			continue
		}
		if owner := preprocessingOwner(field); owner != "" && !seen[owner] {
			if field == "select_channels" && seen["pick_eeg"] {
				return nil, fmt.Errorf("已使用 pick_eeg（自动保留全部 EEG 通道并剔除外周通道），无需再传 select_channels；若需挑选指定通道子集，请把 operations 中的 pick_eeg 改为 pick_channels")
			}
			return nil, fmt.Errorf("参数 %s 需要对应的 %s 操作，不能静默忽略", field, owner)
		}
	}
	for _, op := range plan.UserOperations {
		if !seen[op] {
			return nil, fmt.Errorf("用户要求的 %s 未包含在 operations 中", op)
		}
	}
	if required == nil {
		required = []map[string]any{}
	}
	if !containsField(plan.UserFields, "full_record") || seen["crop"] {
		plan.FullRecord = false
	}
	if !containsField(plan.UserFields, "output_channels") {
		plan.OutputChannels = nil
	}
	return json.Marshal(map[string]any{
		"source_id": plan.SourceID, "steps": steps,
		"requirements": map[string]any{
			"quote": plan.UserQuote, "steps": required, "exact_steps": plan.ExactOperations,
			"full_record": plan.FullRecord, "channels": plan.OutputChannels,
		},
	})
}

func preprocessingOwner(field string) string {
	for _, op := range []string{"crop", "pick_channels", "rereference", "notch", "bandpass", "resample", "remove_baseline", "normalize"} {
		for _, key := range []string{"start_s", "end_s", "channels", "method", "channel", "freq", "q", "low", "high", "order", "phase", "target_hz", "seconds", "drop"} {
			if preprocessingField(op, key) == field && field != "" {
				return op
			}
		}
	}
	if field == "chosen_iir_order" {
		return "bandpass"
	}
	return ""
}

func containsField(fields []string, name string) bool {
	if name == "" {
		return false
	}
	for _, field := range fields {
		if field == name {
			return true
		}
	}
	return false
}

func preprocessingField(op, key string) string {
	fields := map[string]map[string]string{
		"crop":            {"start_s": "crop_start_s", "end_s": "crop_end_s"},
		"pick_channels":   {"channels": "select_channels"},
		"rereference":     {"method": "reference_method", "channel": "reference_channel"},
		"notch":           {"freq": "notch_hz", "q": "notch_q"},
		"bandpass":        {"low": "bandpass_low_hz", "high": "bandpass_high_hz", "method": "bandpass_kind", "order": "bandpass_iir_order", "phase": "zero_phase"},
		"resample":        {"target_hz": "resample_hz"},
		"remove_baseline": {"seconds": "baseline_seconds", "drop": "drop_baseline"},
		"normalize":       {"method": "normalize_method"},
	}
	return fields[op][key]
}
func compilePreprocessingStep(op string, p preprocessingPlan) (map[string]any, map[string]any, error) {
	step, constraint := map[string]any{"op": op}, map[string]any{"op": op}
	set := func(key string, value any) { step[key], constraint[key] = value, value }
	switch op {
	case "crop":
		if p.CropStartS == nil && p.CropEndS == nil {
			return nil, nil, fmt.Errorf("crop 需要提供 crop_start_s 或 crop_end_s（单位：秒）")
		}
		if (p.CropStartS != nil && *p.CropStartS < 0) || (p.CropEndS != nil && *p.CropEndS < 0) {
			return nil, nil, fmt.Errorf("crop 起止时间不能为负数")
		}
		if p.CropStartS != nil && p.CropEndS != nil && *p.CropEndS <= *p.CropStartS {
			return nil, nil, fmt.Errorf("crop_end_s 必须大于 crop_start_s")
		}
		if p.CropStartS != nil {
			set("start_s", *p.CropStartS)
		}
		if p.CropEndS != nil {
			set("end_s", *p.CropEndS)
		}
	case "pick_eeg":
	case "pick_channels":
		if len(p.SelectChannels) == 0 {
			return nil, nil, fmt.Errorf("pick_channels 需要 select_channels，按用户要求填写通道名称与顺序")
		}
		set("channels", p.SelectChannels)
	case "rereference":
		method := p.ReferenceMethod
		if method == "" && p.ReferenceChannel != "" {
			method = "channel"
		} else if method == "" || method == "average" {
			method = "car"
		}
		if method == "car" && p.ReferenceChannel != "" {
			return nil, nil, fmt.Errorf("平均重参考不能同时指定单通道参考；请保持用户要求修正")
		}
		if method != "car" && method != "channel" {
			return nil, nil, fmt.Errorf("rereference 需要明确的 reference_method=car/channel；自主选择的值放 chosen")
		}
		step["method"] = method
		if p.ReferenceMethod != "" {
			constraint["method"] = method
		}
		if method == "channel" {
			if p.ReferenceChannel == "" {
				return nil, nil, fmt.Errorf("channel 重参考需要 reference_channel")
			}
			set("channel", p.ReferenceChannel)
		}
	case "notch":
		if p.NotchHz == nil {
			return nil, nil, fmt.Errorf("notch 需要 notch_hz")
		}
		set("freq", *p.NotchHz)
		if p.NotchQ != nil {
			set("q", *p.NotchQ)
		}
	case "bandpass":
		if p.LowHz == nil || p.HighHz == nil {
			return nil, nil, fmt.Errorf("bandpass 必须成对提供 bandpass_low_hz 和 bandpass_high_hz，不能用默认频带补全遗漏的用户要求")
		}
		set("low", *p.LowHz)
		set("high", *p.HighHz)
		if (p.RequestedOrder != nil && *p.RequestedOrder < 1) || (p.ChosenOrder != nil && *p.ChosenOrder < 1) {
			return nil, nil, fmt.Errorf("Butterworth 阶数必须是正整数")
		}
		switch p.Kind {
		case "butterworth":
			set("method", "iir")
		case "fir":
			set("method", "fir")
			if p.RequestedOrder != nil || p.ChosenOrder != nil {
				return nil, nil, fmt.Errorf("窗函数 FIR 不接受 IIR 阶数，不能把 Butterworth 阶数传给 FIR")
			}
		default:
			return nil, nil, fmt.Errorf("bandpass 需要明确的 bandpass_kind=butterworth/fir；自主选择的算法放 chosen")
		}
		if p.RequestedOrder != nil {
			if p.ChosenOrder != nil {
				return nil, nil, fmt.Errorf("已指定 bandpass_iir_order 时不再填写 chosen_iir_order")
			}
			set("order", *p.RequestedOrder)
		} else if p.ChosenOrder != nil {
			step["order"] = *p.ChosenOrder
		}
		if p.ZeroPhase != nil {
			if !*p.ZeroPhase {
				return nil, nil, fmt.Errorf("当前 preprocess 仅支持零相位滤波；因果滤波需另行实现并验收")
			}
			constraint["phase"] = "zero"
		}
	case "resample":
		if p.ResampleHz == nil {
			return nil, nil, fmt.Errorf("resample 需要 resample_hz")
		}
		set("target_hz", *p.ResampleHz)
	case "remove_baseline":
		if p.BaselineSeconds != nil {
			set("seconds", *p.BaselineSeconds)
		}
		if p.DropBaseline != nil {
			set("drop", *p.DropBaseline)
		}
	case "normalize":
		if p.NormalizeMethod != "" {
			set("method", p.NormalizeMethod)
		}
	default:
		return nil, nil, fmt.Errorf("未知预处理操作 %s", op)
	}
	return step, constraint, nil
}
