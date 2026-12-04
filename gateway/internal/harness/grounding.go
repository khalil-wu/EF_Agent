package harness

import (
	"math"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var (
	fencedBlockRe   = regexp.MustCompile("(?s)```([A-Za-z0-9_+\\-]*)\\s*\\n?(.*?)```")
	inlineIDOrURLRe = regexp.MustCompile(`(?i)(?:https?://\S+|artifact://[A-Za-z0-9_.-]+|\b(?:art|sig|vid|img|doc|k|ses|ws|upl|run)_[0-9a-zA-Z_\-]+)`)
	versionOrStepRe = regexp.MustCompile(`(?m)(?:@\d+\.\d+(?:\.\d+)?|\bv\d+\.\d+(?:\.\d+)?\b|^\s*#{1,6}\s*\d+\.\d+(?:\.\d+)?\b|\b\d+\.\d+\.\d+\b)`)

	// Matches decimal numbers (with optional leading +/- or Unicode minus, and optional trailing %)
	// as well as integers/scientific notation when scanning evidence pools.
	answerDecimalRe = regexp.MustCompile(`(?:^|[^A-Za-z0-9_./\\])([+\-]?\d+\.\d+)(%?)`)
	evidenceNumRe   = regexp.MustCompile(`[+\-]?(?:\d+\.\d+|\d+)(?:[eE][+\-]?\d+)?`)

	deliveryFileRe = regexp.MustCompile(`(?i)(?:^|[\s"'` + "`" + `(\[{:：,，;；])([A-Za-z0-9_\-\x{4e00}-\x{9fa5}][A-Za-z0-9_\-\x{4e00}-\x{9fa5}./]*\.(?:csv|tsv|json|npy|npz|png|edf))\b`)
)

type parsedAnswerDecimal struct {
	raw      string
	val      float64
	decimals int
	isPct    bool
}

// stripNonJSONCodeAndIDs removes non-JSON fenced code blocks (e.g. python/bash snippets),
// opaque identifiers, URLs, and version numbers before extracting deliverable numbers or filenames.
func stripNonJSONCodeAndIDs(text string) string {
	cleaned := fencedBlockRe.ReplaceAllStringFunc(text, func(block string) string {
		sub := fencedBlockRe.FindStringSubmatch(block)
		if len(sub) < 3 {
			return " "
		}
		lang := strings.ToLower(strings.TrimSpace(sub[1]))
		body := strings.TrimSpace(sub[2])
		if lang == "json" || (lang == "" && (strings.HasPrefix(body, "{") || strings.HasPrefix(body, "["))) {
			return "\n" + body + "\n"
		}
		return " "
	})
	cleaned = inlineIDOrURLRe.ReplaceAllString(cleaned, " ")
	cleaned = versionOrStepRe.ReplaceAllString(cleaned, " ")
	return cleaned
}

func normalizeMinus(s string) string {
	return strings.NewReplacer("−", "-", "–", "-", "—", "-").Replace(s)
}

func extractEvidenceNumbers(evidence []string) []float64 {
	var out []float64
	seen := map[float64]bool{}
	for _, chunk := range evidence {
		if chunk == "" {
			continue
		}
		norm := normalizeMinus(chunk)
		for _, tok := range evidenceNumRe.FindAllString(norm, -1) {
			v, err := strconv.ParseFloat(tok, 64)
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			if !seen[v] {
				seen[v] = true
				out = append(out, v)
			}
			if v != 0 && !seen[-v] {
				// Sign flips (e.g. A-B vs B-A or magnitude reporting) are grounded in the same measurement.
				seen[-v] = true
				out = append(out, -v)
			}
		}
	}
	return out
}

func extractAnswerDecimals(cleaned string) ([]parsedAnswerDecimal, []float64) {
	norm := normalizeMinus(cleaned)
	var decimals []parsedAnswerDecimal
	var answerInts []float64
	seenInt := map[float64]bool{}

	for _, tok := range evidenceNumRe.FindAllString(norm, -1) {
		if !strings.Contains(tok, ".") && !strings.ContainsAny(tok, "eE") {
			if iv, err := strconv.ParseFloat(tok, 64); err == nil && !math.IsNaN(iv) && !math.IsInf(iv, 0) && !seenInt[iv] {
				seenInt[iv] = true
				answerInts = append(answerInts, iv)
			}
		}
	}

	matches := answerDecimalRe.FindAllStringSubmatch(norm, -1)
	for _, m := range matches {
		if len(m) < 3 {
			continue
		}
		numStr := m[1]
		pct := m[2] == "%"
		v, err := strconv.ParseFloat(numStr, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		dot := strings.IndexByte(numStr, '.')
		dec := 0
		if dot >= 0 {
			dec = len(numStr) - dot - 1
		}
		display := numStr
		if pct {
			display += "%"
		}
		decimals = append(decimals, parsedAnswerDecimal{
			raw:      display,
			val:      v,
			decimals: dec,
			isPct:    pct,
		})
	}
	return decimals, answerInts
}

func matchesWithinPrecision(target float64, decimals int, candidate float64) bool {
	tol := 0.55 * math.Pow10(-decimals)
	if tol < 1e-12 {
		tol = 1e-12
	}
	return math.Abs(target-candidate) <= tol
}

func directEvidenceMatch(d parsedAnswerDecimal, evNums []float64) (bool, float64) {
	for _, e := range evNums {
		if matchesWithinPrecision(d.val, d.decimals, e) {
			return true, e
		}
		if matchesWithinPrecision(d.val, d.decimals, e*100.0) {
			return true, e * 100.0
		}
		if matchesWithinPrecision(d.val, d.decimals, e/100.0) {
			return true, e / 100.0
		}
	}
	return false, 0
}

// UngroundedNumbers returns deduplicated decimal tokens in answer that cannot be traced to any number
// in evidence (within displayed rounding precision, *100 or /100 percentage scaling, or pairwise a±b, a*b, a/b
// combinations of grounded numbers appearing in the answer).
func UngroundedNumbers(answer string, evidence []string) []string {
	cleaned := stripNonJSONCodeAndIDs(answer)
	ansDecimals, ansInts := extractAnswerDecimals(cleaned)
	if len(ansDecimals) == 0 {
		return nil
	}
	evNums := extractEvidenceNumbers(evidence)
	if len(evNums) == 0 {
		seen := map[string]bool{}
		var out []string
		for _, d := range ansDecimals {
			if !seen[d.raw] {
				seen[d.raw] = true
				out = append(out, d.raw)
			}
		}
		return out
	}

	evSet := map[float64]bool{}
	for _, e := range evNums {
		evSet[e] = true
	}

	var anchors []float64
	addAnchor := func(v float64) {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return
		}
		for _, existing := range anchors {
			if math.Abs(existing-v) <= 1e-12 {
				return
			}
		}
		anchors = append(anchors, v)
	}

	for _, iv := range ansInts {
		if evSet[iv] {
			addAnchor(iv)
		}
	}

	groundedFlags := make([]bool, len(ansDecimals))
	for i, d := range ansDecimals {
		if ok, exact := directEvidenceMatch(d, evNums); ok {
			groundedFlags[i] = true
			addAnchor(d.val)
			addAnchor(exact)
			if d.isPct {
				addAnchor(d.val / 100.0)
				addAnchor(exact / 100.0)
			}
		}
	}

	// Second pass: pairwise algebraic derivations (a±b, a*b, a/b, and *100 percentage ratios) from grounded anchors.
	for i, d := range ansDecimals {
		if groundedFlags[i] {
			continue
		}
		if matchesPairwiseAnchorOp(d, anchors) {
			groundedFlags[i] = true
		}
	}

	seen := map[string]bool{}
	var ungrounded []string
	for i, d := range ansDecimals {
		if !groundedFlags[i] && !seen[d.raw] {
			seen[d.raw] = true
			ungrounded = append(ungrounded, d.raw)
		}
	}
	return ungrounded
}

func matchesPairwiseAnchorOp(d parsedAnswerDecimal, anchors []float64) bool {
	if len(anchors) == 0 {
		return false
	}
	check := func(cand float64) bool {
		if math.IsNaN(cand) || math.IsInf(cand, 0) {
			return false
		}
		return matchesWithinPrecision(d.val, d.decimals, cand) ||
			matchesWithinPrecision(d.val, d.decimals, cand*100.0) ||
			matchesWithinPrecision(d.val, d.decimals, cand/100.0)
	}
	for i := 0; i < len(anchors); i++ {
		a := anchors[i]
		for j := 0; j < len(anchors); j++ {
			b := anchors[j]
			if check(a+b) || check(a-b) || check(a*b) {
				return true
			}
			if math.Abs(b) > 1e-12 && check(a/b) {
				return true
			}
		}
	}
	return false
}

// UnverifiedDeliveryFiles returns filenames (.csv/.tsv/.json/.npy/.npz/.png/.edf) mentioned in answer
// that do not match any known file path/basename or session text source.
func UnverifiedDeliveryFiles(answer string, knownPaths []string, haystacks []string) []string {
	cleaned := stripNonJSONCodeAndIDs(answer)
	matches := deliveryFileRe.FindAllStringSubmatch(cleaned, -1)
	if len(matches) == 0 {
		return nil
	}
	knownExact := map[string]bool{}
	knownBase := map[string]bool{}
	for _, p := range knownPaths {
		norm := strings.ToLower(strings.TrimSpace(strings.ReplaceAll(p, `\`, "/")))
		if norm == "" {
			continue
		}
		knownExact[norm] = true
		knownExact[strings.TrimPrefix(norm, "./")] = true
		knownBase[filepath.Base(norm)] = true
	}

	var combinedHaystack strings.Builder
	for _, h := range haystacks {
		if h != "" {
			combinedHaystack.WriteString(strings.ToLower(strings.ReplaceAll(h, `\`, "/")))
			combinedHaystack.WriteByte('\n')
		}
	}
	blob := combinedHaystack.String()

	seen := map[string]bool{}
	var unknown []string
	for _, m := range matches {
		if len(m) < 2 {
			continue
		}
		rawFile := strings.TrimSpace(m[1])
		norm := strings.ToLower(strings.TrimPrefix(strings.ReplaceAll(rawFile, `\`, "/"), "./"))
		base := filepath.Base(norm)
		if base == "" || strings.HasPrefix(base, ".") {
			continue
		}
		if knownExact[norm] || knownBase[base] || (blob != "" && strings.Contains(blob, base)) {
			continue
		}
		if !seen[rawFile] {
			seen[rawFile] = true
			unknown = append(unknown, rawFile)
		}
	}
	return unknown
}
