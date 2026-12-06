package eeg

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/llm"
)

const orderNumber = `([0-9]+|[一二两三四五六七八九十]+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)`

var (
	ordinalOrder = regexp.MustCompile(`(?i)` + orderNumber + `(?:st|nd|rd|th)?[\s-]*(?:阶|\border\b)`)
	namedOrder   = regexp.MustCompile(`(?i)(?:filter\s+order|butterworth\s+order|iir\s+order|阶数)\s*(?:of\s+|为\s*|是\s*|[=:：]\s*)?` + orderNumber)

	standaloneCAR           = regexp.MustCompile(`(?i)\bcar\b`)
	clauseSplitRe           = regexp.MustCompile(`[，,。；;.!?\n]+`)
	explicitElectrodePickRe = regexp.MustCompile(`(?i)(?:保留|选择|选出|选取|提取|输出|仅|只|仅用|只用|pick|select|keep|retain|use only|restrict|limit to)[^，,。；;\n]{0,32}\b(?:fp[12z]|af[3478z]|f[1-8z]|ft[7-9]|ft10|fc[1-6z]|c[1-6z]|cp[1-6z]|tp[7-9]|tp10|p[1-8z]|po[3478z]|o[12z]|t[3-8]|cz|pz|fz|oz|iz|m[12]|a[12])\b`)
	mainsFreqNotchRe        = regexp.MustCompile(`(?i)(?:^|[^0-9.\-–—~至到])\b(?:50|60)(?:\.0+)?\s*hz\b`)
	cropRangeRe             = regexp.MustCompile(`(?i)\b\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds|秒)?\s*(?:[-–—~]|至|到|to)\s*\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds|秒)\b`)
	cropBetweenRangeRe      = regexp.MustCompile(`(?i)\b(?:from|between)\s+\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)?\s*(?:to|and)\s*\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)\b`)
	cropRelativeDurationRe  = regexp.MustCompile(`(?i)(?:\b(?:first|initial|last|final|leading|trailing|beginning|opening)\s+\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds|min|mins|minute|minutes)\b|(?:前|后|最初|最后|开头|末尾)\s*\d+(?:\.\d+)?\s*(?:秒|分钟))`)
)

var clauseNegations = []string{
	"不额外", "不增加", "不要", "不得", "不做", "不用", "无需", "禁止", "切勿",
	"do not", "don't", "without", "no extra", "no other", "avoid", "never ",
}

var keepAllChannelsWording = []string{
	"保留全部通道", "保留所有通道", "全部通道", "所有通道", "通道不变", "保持采样率和通道不变",
	"keep all channels", "all channels", "channels unchanged",
}

var exclusiveWording = []string{
	"不额外", "不增加", "不要增加", "不做其他", "不做其它", "不要其他", "只做", "仅做", "完整顺序", "严格按顺序", "no other", "nothing else", "only apply",
}

var quotePunctReplacer = strings.NewReplacer(
	"`", "",
	"**", "",
	"（", "(",
	"）", ")",
	"【", "[",
	"】", "]",
	"［", "[",
	"］", "]",
	"｛", "{",
	"｝", "}",
	"，", ",",
	"。", ".",
	"；", ";",
	"：", ":",
	"！", "!",
	"？", "?",
	"、", ",",
	"“", `"`,
	"”", `"`,
	"‘", "'",
	"’", "'",
	"～", "~",
	"—", "-",
	"–", "-",
	"−", "-",
)

var (
	quoteSpaceAroundPunctRe = regexp.MustCompile(`\s*([()\[\]{},.;:!?~])\s*`)
	quoteLineListPrefixRe   = regexp.MustCompile(`(?m)^\s*(?:\(\d+\)|\d+[.)、])\s+`)
	quoteInlineListPrefixRe = regexp.MustCompile(`([:：;；])\s*(?:\(\d+\)|\d+[.)])\s+`)
)

// NormalizeQuoteText strips Markdown backticks/bold markers, numbered list prefixes, converts full-width
// brackets/punctuation to ASCII half-width, collapses whitespace, and normalizes spacing around punctuation.
func NormalizeQuoteText(s string) string {
	stripped := quoteLineListPrefixRe.ReplaceAllString(s, "")
	stripped = quoteInlineListPrefixRe.ReplaceAllString(stripped, "$1 ")
	replaced := quotePunctReplacer.Replace(stripped)
	collapsed := strings.Join(strings.Fields(replaced), " ")
	return strings.TrimSpace(quoteSpaceAroundPunctRe.ReplaceAllString(collapsed, "$1"))
}

// QuoteContainedInRequest checks whether quote is contained in request either verbatim or after quote normalization.
func QuoteContainedInRequest(request, quote string) bool {
	if strings.TrimSpace(quote) == "" {
		return false
	}
	if strings.Contains(request, quote) {
		return true
	}
	nq := NormalizeQuoteText(quote)
	if nq == "" {
		return false
	}
	return strings.Contains(NormalizeQuoteText(request), nq)
}

// GroundPreprocessOrder anchors filter order, channel selection, and operation claims against user prompt evidence.
func GroundPreprocessOrder(requestText string, manifests []*contracts.Manifest, messages []llm.Message, rawArgs json.RawMessage) (json.RawMessage, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(rawArgs, &fields); err != nil {
		return rawArgs, err
	}
	if _, legacy := fields["steps"]; legacy {
		return rawArgs, nil
	}
	var operations []string
	_ = json.Unmarshal(fields["operations"], &operations)
	if err := GroundOperations(requestText, manifests, fields, operations); err != nil {
		return rawArgs, err
	}
	var chosen map[string]json.RawMessage
	_ = json.Unmarshal(fields["chosen"], &chosen)
	request := strings.ToLower(requestText)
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
	if !notch && !HasPositiveOperationEvidence(requestText, "notch", manifests) {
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
		out, _ := json.Marshal(fields)
		return out, nil
	}
	orders := ExplicitFilterOrders(requestText)
	if len(orders) > 1 {
		var quote string
		_ = json.Unmarshal(fields["user_quote"], &quote)
		if !QuoteContainedInRequest(requestText, quote) {
			return rawArgs, fmt.Errorf("user_quote 必须来自当前用户请求")
		}
		orders = ExplicitFilterOrders(quote)
		if len(orders) != 1 {
			return rawArgs, fmt.Errorf("请求含多个滤波阶数，请用 user_quote 精确定位本条信号的预处理要求")
		}
	}
	if len(orders) == 0 && inheritsProcessing(requestText) {
		orders = priorExplicitOrder(messages)
	}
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
			return rawArgs, err
		}
		if selected != nil && *selected != number {
			return rawArgs, fmt.Errorf("同时给出多个不同阶数；每个参数只填写一次")
		}
		cp := number
		selected = &cp
	}
	if len(orders) == 1 {
		expected := orders[0]
		if selected != nil && *selected != expected {
			return rawArgs, fmt.Errorf("用户原句指定 %d 阶，计划提供 %d 阶；保持原要求修正，不能替换阶数", expected, *selected)
		}
		fields["bandpass_iir_order"], _ = json.Marshal(expected)
		delete(fields, "chosen_iir_order")
		delete(chosen, "bandpass_iir_order")
	} else if value, declared := fields["bandpass_iir_order"]; declared {
		delete(fields, "bandpass_iir_order")
		fields["chosen_iir_order"] = value
		delete(chosen, "bandpass_iir_order")
	}
	if chosen != nil {
		fields["chosen"], _ = json.Marshal(chosen)
	}
	out, _ := json.Marshal(fields)
	return out, nil
}

// ExplicitFilterOrders extracts affirmative Butterworth/IIR filter orders from natural language.
func ExplicitFilterOrders(text string) []int {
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

func priorExplicitOrder(messages []llm.Message) []int {
	for i := len(messages) - 1; i >= 0; i-- {
		for _, call := range messages[i].ToolCalls {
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
					if messages[j].Role == "user" {
						grounded = QuoteContainedInRequest(messages[j].Content, plan.Quote)
						break
					}
				}
				numbers := ExplicitFilterOrders(plan.Quote)
				if grounded && len(numbers) == 1 && numbers[0] == *plan.Order {
					return numbers
				}
			}
		}
	}
	return nil
}

// HasPositiveOperationEvidence checks clause-by-clause whether the user affirmatively asked for op,
// prioritizing actual Manifest.ChannelNames before 10-10/10-20 electrode regexes and recognizing 50/60 Hz mains notch phrases.
func HasPositiveOperationEvidence(request string, op string, manifests []*contracts.Manifest) bool {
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
		case "crop":
			if containsAny(clause, "裁剪", "截取", "切取", "片段", "时段", "区间", "crop", "trim", "slice") ||
				cropRangeRe.MatchString(clause) || cropBetweenRangeRe.MatchString(clause) || cropRelativeDurationRe.MatchString(clause) {
				return true
			}
		case "notch":
			if containsAny(clause, "陷波", "notch", "工频", "line noise", "电源干扰") {
				return true
			}
			if mainsFreqNotchRe.MatchString(clause) &&
				(containsAny(clause, "滤除", "去除", "剔除", "消除", "抑制", "干扰", "噪声", "remove", "suppress", "eliminate", "noise") ||
					!containsAny(clause, "带通", "低通", "高通", "重采样", "采样率", "bandpass", "lowpass", "highpass", "resample", "sampling")) {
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
			if containsAny(clause, "参考", "reference", "mastoid", "乳突", "re-ref", "average ref", "avg ref") || standaloneCAR.MatchString(clause) {
				return true
			}
		case "pick_channels":
			if containsAny(clause, keepAllChannelsWording...) {
				continue
			}
			hasPickVerb := containsAny(clause, "保留", "选择", "选出", "选取", "提取", "仅", "只", "指定", "输出", "仅用", "只用", "pick", "select", "keep", "retain", "use only", "restrict", "limit to")
			if hasPickVerb && clauseMentionsManifestChannel(clause, manifests) {
				return true
			}
			if explicitElectrodePickRe.MatchString(clause) {
				return true
			}
			hasChannelNoun := (strings.Contains(clause, "通道") && !strings.Contains(clause, "通道数")) ||
				containsAny(clause, "电极", "导联", "channel", "electrode")
			if hasChannelNoun && hasPickVerb {
				return true
			}
		default:
			return true
		}
	}
	return false
}

func clauseMentionsManifestChannel(lowerClause string, manifests []*contracts.Manifest) bool {
	for _, m := range manifests {
		if m == nil {
			continue
		}
		for _, ch := range m.ChannelNames {
			target := strings.ToLower(strings.TrimSpace(ch))
			if len(target) < 2 {
				continue
			}
			if containsChannelToken(lowerClause, target) {
				return true
			}
		}
	}
	return false
}

func containsChannelToken(s, token string) bool {
	idx := 0
	for {
		pos := strings.Index(s[idx:], token)
		if pos < 0 {
			return false
		}
		abs := idx + pos
		end := abs + len(token)
		leftOK := abs == 0 || !isASCIILetterOrDigit(s[abs-1])
		rightOK := end == len(s) || !isASCIILetterOrDigit(s[end])
		if leftOK && rightOK {
			return true
		}
		idx = abs + 1
	}
}

func isASCIILetterOrDigit(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

// GroundOperations rejects unrequested operations when exact_operations is claimed or extra steps are forbidden.
func GroundOperations(request string, manifests []*contracts.Manifest, fields map[string]json.RawMessage, operations []string) error {
	text := strings.ToLower(request)
	evidenced := func(op string) bool {
		return HasPositiveOperationEvidence(request, op, manifests)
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
