package hooks

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"eegagent/gateway/internal/agent"
)

const orderNumber = `([0-9]+|[一二两三四五六七八九十]+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)`

var ordinalOrder = regexp.MustCompile(`(?i)` + orderNumber + `(?:st|nd|rd|th)?[\s-]*(?:阶|\border\b)`)
var namedOrder = regexp.MustCompile(`(?i)(?:filter\s+order|butterworth\s+order|iir\s+order|阶数)\s*(?:of\s+|为\s*|是\s*|[=:：]\s*)?` + orderNumber)

// Ground order against user evidence, not a model's declaration that its own default is explicit.
// This only recognizes common exact Chinese/English filter-order phrases, not arbitrary intent.
func groundPreprocessOrder(s *agent.Session, call agent.ToolCall) (agent.ToolCall, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(call.Args, &fields); err != nil {
		return call, err
	}
	if _, legacy := fields["steps"]; legacy {
		return call, nil
	}
	var operations []string
	_ = json.Unmarshal(fields["operations"], &operations)
	if err := groundOperations(s.PreprocessRequest, fields, operations); err != nil {
		return call, err
	}
	var chosen map[string]json.RawMessage
	_ = json.Unmarshal(fields["chosen"], &chosen)
	request := strings.ToLower(s.PreprocessRequest)
	if containsAny(request, "平均重参考", "平均参考", "common average reference") &&
		!containsAny(request, "不要平均", "不用平均", "不做平均", "without average") {
		for _, op := range operations {
			if op == "rereference" {
				fields["reference_method"] = json.RawMessage(`"car"`)
				delete(chosen, "reference_method")
			}
		}
	}
	notch := false
	for _, op := range operations {
		notch = notch || op == "notch"
	}
	if !notch && !containsAny(request, "陷波", "notch") {
		delete(fields, "notch_hz")
		delete(fields, "notch_q")
		delete(chosen, "notch_hz")
		delete(chosen, "notch_q")
	}
	bandpass := false
	for _, op := range operations {
		bandpass = bandpass || op == "bandpass"
	}
	if !bandpass {
		if chosen != nil {
			fields["chosen"], _ = json.Marshal(chosen)
		}
		call.Args, _ = json.Marshal(fields)
		return call, nil
	}
	orders := explicitFilterOrders(s.PreprocessRequest)
	if len(orders) > 1 {
		var quote string
		_ = json.Unmarshal(fields["user_quote"], &quote)
		if !strings.Contains(s.PreprocessRequest, quote) {
			return call, fmt.Errorf("user_quote 必须来自当前用户请求")
		}
		orders = explicitFilterOrders(quote)
		if len(orders) != 1 {
			return call, fmt.Errorf("请求含多个滤波阶数，请用 user_quote 精确定位本条信号的预处理要求")
		}
	}
	if len(orders) == 0 && inheritsProcessing(s.PreprocessRequest) {
		orders = priorExplicitOrder(s)
	}
	// Phase is fixed by this scientific API, not an autonomous choice.
	delete(chosen, "zero_phase")
	if containsAny(request, "零相位", "zero-phase", "zero phase") &&
		!containsAny(request, "不要零相位", "不用零相位", "not zero-phase", "not zero phase") {
		fields["zero_phase"] = json.RawMessage("true")
	}
	var selected *int
	for _, value := range []json.RawMessage{fields["bandpass_iir_order"], fields["chosen_iir_order"], chosen["bandpass_iir_order"]} {
		if len(value) == 0 || string(value) == "null" {
			continue
		}
		var number int
		if err := json.Unmarshal(value, &number); err != nil {
			return call, err
		}
		if selected != nil && *selected != number {
			return call, fmt.Errorf("同时给出多个不同阶数；每个参数只填写一次")
		}
		copy := number
		selected = &copy
	}
	if len(orders) == 1 {
		expected := orders[0]
		if selected != nil && *selected != expected {
			return call, fmt.Errorf("用户原句指定 %d 阶，计划提供 %d 阶；保持原要求修正，不能替换阶数", expected, *selected)
		}
		fields["bandpass_iir_order"], _ = json.Marshal(expected)
		delete(fields, "chosen_iir_order")
		delete(chosen, "bandpass_iir_order")
	} else if value, declared := fields["bandpass_iir_order"]; declared {
		// Preserve execution, but do not freeze an uncorroborated default as the user's requirement.
		delete(fields, "bandpass_iir_order")
		fields["chosen_iir_order"] = value
		delete(chosen, "bandpass_iir_order")
	}
	if chosen != nil {
		fields["chosen"], _ = json.Marshal(chosen)
	}
	call.Args, _ = json.Marshal(fields)
	return call, nil
}

func explicitFilterOrders(text string) []int {
	seen := map[int]bool{}
	var result []int
	for _, pattern := range []*regexp.Regexp{ordinalOrder, namedOrder} {
		for _, match := range pattern.FindAllStringSubmatchIndex(text, -1) {
			start, end := match[0], match[1]
			left := strings.LastIndexAny(text[:start], "，,。；;.!?\n")
			if left < 0 {
				left = 0
			} else {
				_, width := utf8.DecodeRuneInString(text[left:])
				left += width
			}
			right := strings.IndexAny(text[end:], "，,。；;.!?\n")
			if right < 0 {
				right = len(text) - end
			}
			prefix, suffix := strings.ToLower(text[left:start]), strings.ToLower(text[end:end+right])
			clause := strings.ToLower(text[left : end+right])
			if !containsAny(clause, "butterworth", "iir", "filter", "bandpass", "滤波", "带通") ||
				containsAny(prefix, "不要", "不得", "不用", "不采用", "do not", "don't", "avoid", "without") ||
				strings.HasPrefix(strings.TrimSpace(suffix), "差分") {
				continue
			}
			number := parseOrderNumber(strings.ToLower(text[match[2]:match[3]]))
			if number > 0 && !seen[number] {
				seen[number] = true
				result = append(result, number)
			}
		}
	}
	return result
}

func parseOrderNumber(value string) int {
	if number, err := strconv.Atoi(value); err == nil {
		return number
	}
	english := map[string]int{"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
		"seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
	if number := english[value]; number != 0 {
		return number
	}
	total, digit := 0, 0
	for _, char := range value {
		if char == '十' {
			if digit == 0 {
				digit = 1
			}
			total, digit = total+digit*10, 0
		} else {
			digit = map[rune]int{'一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}[char]
		}
	}
	return total + digit
}

func containsAny(text string, values ...string) bool {
	for _, value := range values {
		if strings.Contains(text, value) {
			return true
		}
	}
	return false
}

func inheritsProcessing(request string) bool {
	return containsAny(strings.ToLower(request), "其余不变", "其他不变", "其余保持", "otherwise unchanged", "other parameters unchanged", "same order as before")
}

func priorExplicitOrder(s *agent.Session) []int {
	for i := len(s.Messages) - 1; i >= 0; i-- {
		for _, call := range s.Messages[i].ToolCalls {
			if call.Function.Name != "preprocess" {
				continue
			}
			var plan struct {
				Order *int   `json:"bandpass_iir_order"`
				Quote string `json:"user_quote"`
			}
			if json.Unmarshal([]byte(call.Function.Arguments), &plan) == nil && plan.Order != nil {
				grounded := false
				for j := i - 1; j >= 0; j-- {
					if s.Messages[j].Role == "user" {
						grounded = plan.Quote != "" && strings.Contains(s.Messages[j].Content, plan.Quote)
						break
					}
				}
				numbers := explicitFilterOrders(plan.Quote)
				if grounded && len(numbers) == 1 && numbers[0] == *plan.Order {
					return numbers
				}
			}
		}
	}
	return nil
}

var standaloneCAR = regexp.MustCompile(`(?i)\bcar\b`)
var clauseSplitRe = regexp.MustCompile(`[，,。；;.!?\n]+`)
var explicitElectrodePickRe = regexp.MustCompile(`(?i)(?:保留|选择|选出|选取|提取|输出|仅|只|pick|select|keep|retain)[^，,。；;\n]{0,24}\b(?:fp[12z]|af[3478z]|f[1-8z]|fc[1-6z]|c[1-6z]|cp[1-6z]|p[1-8z]|po[3478z]|o[12z]|t[3-8]|cz|pz|fz|oz)\b`)

var clauseNegations = []string{
	"不额外", "不增加", "不要", "不得", "不做", "不用", "无需", "禁止", "切勿",
	"do not", "don't", "without", "no extra", "no other", "avoid", "never ",
}

var keepAllChannelsWording = []string{
	"保留全部通道", "保留所有通道", "全部通道", "所有通道", "通道不变", "保持采样率和通道不变",
	"keep all channels", "all channels", "channels unchanged",
}

// hasPositiveOperationEvidence checks clause-by-clause whether the user affirmatively asked for op,
// ignoring negated clauses (e.g. "不额外滤波或归一化") and invariance clauses (e.g. "保留全部通道", "保持采样率不变").
func hasPositiveOperationEvidence(request string, op string) bool {
	if strings.TrimSpace(request) == "" {
		return true
	}
	clauses := clauseSplitRe.Split(strings.ToLower(request), -1)
	for _, raw := range clauses {
		clause := strings.TrimSpace(raw)
		if clause == "" || containsAny(clause, clauseNegations...) {
			continue
		}
		switch op {
		case "notch":
			if containsAny(clause, "陷波", "notch", "工频", "line noise", "电源干扰") {
				return true
			}
		case "normalize":
			if containsAny(clause, "归一化", "标准化", "z-score", "zscore", "minmax", "min-max", "normaliz") {
				return true
			}
		case "remove_baseline":
			if containsAny(clause, "基线", "baseline") {
				return true
			}
		case "bandpass":
			if containsAny(clause, "带通", "bandpass", "band-pass", "滤波", "filter", "fir", "butterworth", "iir") {
				return true
			}
		case "resample":
			if containsAny(clause, "重采样", "降采样", "升采样", "下采样", "上采样", "resample", "downsampl", "upsampl", "采样到", "采样至") {
				return true
			}
		case "rereference":
			if containsAny(clause, "参考", "reference", "mastoid", "乳突") || standaloneCAR.MatchString(clause) {
				return true
			}
		case "pick_channels":
			if containsAny(clause, keepAllChannelsWording...) {
				continue
			}
			if explicitElectrodePickRe.MatchString(clause) {
				return true
			}
			hasChannelNoun := (strings.Contains(clause, "通道") && !strings.Contains(clause, "通道数")) ||
				containsAny(clause, "电极", "导联", "channel", "electrode")
			if hasChannelNoun && containsAny(clause, "保留", "选择", "选出", "选取", "提取", "仅", "只", "指定", "输出", "pick", "select", "keep", "retain") {
				return true
			}
		default:
			return true
		}
	}
	return false
}

var exclusiveWording = []string{"不额外", "不增加", "不要增加", "不做其他", "不做其它", "不要其他", "只做", "仅做", "完整顺序", "严格按顺序", "no other", "nothing else", "only apply"}

// groundOperations rejects operations the user never asked for when the plan claims a complete user pipeline
// or the user excluded extra processing, and drops unsupported claims from user_operations otherwise.
func groundOperations(request string, fields map[string]json.RawMessage, operations []string) error {
	text := strings.ToLower(request)
	evidenced := func(op string) bool {
		return hasPositiveOperationEvidence(request, op)
	}
	exact := string(fields["exact_operations"]) == "true"
	if exact || containsAny(text, exclusiveWording...) {
		for _, op := range operations {
			if !evidenced(op) {
				return fmt.Errorf("operations 中的 %s 在用户请求中没有依据，而用户给定了完整流程或要求不增加其他处理；删除该操作，不要把自主选择写成用户要求", op)
			}
		}
		return nil
	}
	var claimed []string
	if json.Unmarshal(fields["user_operations"], &claimed) == nil && claimed != nil {
		var kept []string
		for _, op := range claimed {
			if evidenced(op) {
				kept = append(kept, op)
			}
		}
		fields["user_operations"], _ = json.Marshal(kept)
	}
	return nil
}
