package harness

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sort"
	"strings"
)

// EvidenceLineage records the causal inputs and outputs of one tool execution.
type EvidenceLineage struct {
	InputManifestIDs    []string `json:"input_manifest_ids,omitempty"`
	InputArtifactIDs    []string `json:"input_artifact_ids,omitempty"`
	ProducedManifestIDs []string `json:"produced_manifest_ids,omitempty"`
	ProducedArtifactIDs []string `json:"produced_artifact_ids,omitempty"`
	WorkspaceWrites     []string `json:"workspace_writes,omitempty"`
}

// EvidenceCoverage captures the observed extent of a scientific or tabular computation.
type EvidenceCoverage struct {
	Scope              string    `json:"scope,omitempty"`
	ObservedTimeRangeS []float64 `json:"observed_time_range_s,omitempty"`
	NWindows           int       `json:"n_windows,omitempty"`
	FirstWindowS       []float64 `json:"first_window_s,omitempty"`
	LastWindowS        []float64 `json:"last_window_s,omitempty"`
}

// CheckedFileEvidence is the machine-verified payload integrity record for one file.
type CheckedFileEvidence struct {
	Path             string   `json:"path,omitempty"`
	ArtifactID       string   `json:"artifact_id,omitempty"`
	Ext              string   `json:"ext,omitempty"`
	SizeBytes        int64    `json:"size_bytes,omitempty"`
	SHA256           string   `json:"sha256,omitempty"`
	Finite           *bool    `json:"finite,omitempty"`
	EmptyPayload     bool     `json:"empty_payload,omitempty"`
	NaNCount         int      `json:"nan_count,omitempty"`
	InfCount         int      `json:"inf_count,omitempty"`
	NullNumericCount int      `json:"null_numeric_count,omitempty"`
	NonFinitePaths   []string `json:"non_finite_paths,omitempty"`
}

// IsCorrupted reports whether a checked file contains non-finite values, null numerics, or empty content.
func (f CheckedFileEvidence) IsCorrupted() bool {
	if f.EmptyPayload || f.NaNCount > 0 || f.InfCount > 0 || f.NullNumericCount > 0 {
		return true
	}
	if f.Finite != nil && !*f.Finite {
		return true
	}
	return false
}

// EvidenceIntegrity summarizes payload health across all outputs of a tool execution.
type EvidenceIntegrity struct {
	AllFinite        *bool                 `json:"all_finite,omitempty"`
	EmptyPayload     bool                  `json:"empty_payload,omitempty"`
	NaNCount         int                   `json:"nan_count,omitempty"`
	InfCount         int                   `json:"inf_count,omitempty"`
	NullNumericCount int                   `json:"null_numeric_count,omitempty"`
	NonFinitePaths   []string              `json:"non_finite_paths,omitempty"`
	CheckedFiles     []CheckedFileEvidence `json:"checked_files,omitempty"`
}

// IsCorrupted reports whether the integrity summary flags any invalid numerical or empty output.
func (in EvidenceIntegrity) IsCorrupted() bool {
	if in.EmptyPayload || in.NaNCount > 0 || in.InfCount > 0 || in.NullNumericCount > 0 {
		return true
	}
	if in.AllFinite != nil && !*in.AllFinite {
		return true
	}
	for _, f := range in.CheckedFiles {
		if f.IsCorrupted() {
			return true
		}
	}
	return false
}

// ExecutionEvidenceEnvelope matches the cross-process execution_evidence JSON contract emitted by workers.
type ExecutionEvidenceEnvelope struct {
	Tool            string            `json:"tool"`
	Succeeded       bool              `json:"succeeded"`
	Lineage         EvidenceLineage   `json:"lineage"`
	Coverage        EvidenceCoverage  `json:"coverage"`
	Channels        json.RawMessage   `json:"channels,omitempty"`
	EffectiveParams map[string]any    `json:"effective_params,omitempty"`
	Integrity       EvidenceIntegrity `json:"integrity"`
}

// EvidenceRecord is one immutable entry appended to the session's ExecutionEvidenceLedger.
type EvidenceRecord struct {
	Seq              int               `json:"seq"`
	RunSeq           int               `json:"run_seq"`
	Turn             int               `json:"turn"`
	CallID           string            `json:"call_id"`
	ToolName         string            `json:"tool_name"`
	CanonicalArgsSHA string            `json:"canonical_args_sha,omitempty"`
	Succeeded        bool              `json:"succeeded"`
	ErrorCode        string            `json:"error_code,omitempty"`
	ErrorCategory    ErrorCategory     `json:"error_category,omitempty"`
	ErrorMessage     string            `json:"error_message,omitempty"`
	ErrorFingerprint string            `json:"error_fingerprint,omitempty"`
	Lineage          EvidenceLineage   `json:"lineage,omitempty"`
	Coverage         EvidenceCoverage  `json:"coverage,omitempty"`
	Channels         json.RawMessage   `json:"channels,omitempty"`
	EffectiveParams  map[string]any    `json:"effective_params,omitempty"`
	Integrity        EvidenceIntegrity `json:"integrity,omitempty"`
}

// ArtifactNode tracks provenance edges and staleness in the session's artifact DAG.
type ArtifactNode struct {
	ArtifactID        string    `json:"artifact_id"`
	Kind              string    `json:"kind,omitempty"`
	URI               string    `json:"uri,omitempty"`
	ProducerTool      string    `json:"producer_tool,omitempty"`
	RunSeq            int       `json:"run_seq"`
	Seq               int       `json:"seq"`
	InputManifestIDs  []string  `json:"input_manifest_ids,omitempty"`
	ParentArtifactIDs []string  `json:"parent_artifact_ids,omitempty"`
	ObservedRangeS    []float64 `json:"observed_range_s,omitempty"`
	AllFinite         *bool     `json:"all_finite,omitempty"`
	EmptyPayload      bool      `json:"empty_payload,omitempty"`
	NullNumericCount  int       `json:"null_numeric_count,omitempty"`
	NonFinitePaths    []string  `json:"non_finite_paths,omitempty"`
	Stale             bool      `json:"stale,omitempty"`
	SupersededBy      string    `json:"superseded_by,omitempty"`
	StaleReason       string    `json:"stale_reason,omitempty"`
}

// IsCorrupted reports whether this artifact node failed finite, non-empty, or null-numeric checks.
func (n *ArtifactNode) IsCorrupted() bool {
	if n == nil {
		return false
	}
	if n.EmptyPayload || n.NullNumericCount > 0 {
		return true
	}
	if n.AllFinite != nil && !*n.AllFinite {
		return true
	}
	return false
}

// ExecutionEvidenceLedger persists machine-checkable execution history and the provenance DAG.
type ExecutionEvidenceLedger struct {
	Records   []EvidenceRecord         `json:"records,omitempty"`
	Artifacts map[string]*ArtifactNode `json:"artifacts,omitempty"`
}

// NewLedger creates an initialized ExecutionEvidenceLedger.
func NewLedger() *ExecutionEvidenceLedger {
	return &ExecutionEvidenceLedger{
		Artifacts: map[string]*ArtifactNode{},
	}
}

func (l *ExecutionEvidenceLedger) ensureMaps() {
	if l.Artifacts == nil {
		l.Artifacts = map[string]*ArtifactNode{}
	}
}

// CanonicalArgsDigest hashes canonical JSON arguments for deterministic call tracking.
func CanonicalArgsDigest(raw json.RawMessage) string {
	var v any
	normalized := raw
	if json.Unmarshal(raw, &v) == nil {
		if b, err := json.Marshal(v); err == nil {
			normalized = b
		}
	}
	sum := sha256.Sum256(normalized)
	return hex.EncodeToString(sum[:8])
}

// Append records a tool execution and registers/updates any produced ArtifactNodes.
// When a clean new artifact overwrites the same URI or repairs an earlier corrupted artifact of the same
// producer and kind in the same run, the superseded broken artifact is marked Stale automatically.
func (l *ExecutionEvidenceLedger) Append(rec EvidenceRecord, nodes []*ArtifactNode) int {
	l.ensureMaps()
	rec.Seq = len(l.Records) + 1
	l.Records = append(l.Records, rec)
	for _, node := range nodes {
		if node == nil || node.ArtifactID == "" {
			continue
		}
		cp := *node
		cp.Seq = rec.Seq
		cp.RunSeq = rec.RunSeq
		if cp.ProducerTool == "" {
			cp.ProducerTool = rec.ToolName
		}
		if !cp.IsCorrupted() {
			for prevID, prev := range l.Artifacts {
				if prev == nil || prevID == cp.ArtifactID || prev.Stale {
					continue
				}
				sameFile := cp.URI != "" && prev.URI != "" && cp.URI == prev.URI
				repairedBroken := prev.RunSeq == cp.RunSeq && prev.IsCorrupted() &&
					prev.ProducerTool == cp.ProducerTool && prev.Kind == cp.Kind
				if sameFile || repairedBroken {
					l.InvalidateArtifactSubgraph(prevID, cp.ArtifactID, "已被修复后的重算产物覆盖")
				}
			}
		}
		l.Artifacts[cp.ArtifactID] = &cp
	}
	return rec.Seq
}

// RunStats returns (total, succeeded, failed) tool executions recorded during runSeq.
func (l *ExecutionEvidenceLedger) RunStats(runSeq int) (total, succeeded, failed int) {
	if l == nil {
		return 0, 0, 0
	}
	for _, r := range l.Records {
		if r.RunSeq != runSeq {
			continue
		}
		total++
		if r.Succeeded {
			succeeded++
		} else {
			failed++
		}
	}
	return total, succeeded, failed
}

// TrailingUnrecoveredFailure reports whether the latest substantive tool execution in runSeq failed
// (excluding domain_infeasible blocks where stopping to explain physical limits is expected) without
// any subsequent successful execution recovering the workflow.
func (l *ExecutionEvidenceLedger) TrailingUnrecoveredFailure(runSeq int) (bool, string) {
	if l == nil {
		return false, ""
	}
	for i := len(l.Records) - 1; i >= 0; i-- {
		r := l.Records[i]
		if r.RunSeq != runSeq {
			break
		}
		if r.ToolName == "update_plan" || r.ToolName == "read_skill" ||
			r.ToolName == "read_artifact" || r.ToolName == "read_file" ||
			r.ToolName == "list_files" || r.ToolName == "workspace_files" {
			continue
		}
		if r.Succeeded {
			return false, ""
		}
		if r.ErrorCategory == ErrCatDomainInfeasible {
			return false, ""
		}
		detail := r.ToolName
		if r.ErrorCode != "" {
			detail += " (" + r.ErrorCode + ")"
		}
		if r.ErrorMessage != "" {
			detail += ": " + r.ErrorMessage
		}
		return true, detail
	}
	return false, ""
}

// ConsecutiveFingerprintStreak counts consecutive trailing failures of toolName in runSeq sharing fingerprint.
func (l *ExecutionEvidenceLedger) ConsecutiveFingerprintStreak(runSeq int, toolName, fingerprint string) int {
	if l == nil || fingerprint == "" {
		return 0
	}
	streak := 0
	for i := len(l.Records) - 1; i >= 0; i-- {
		r := l.Records[i]
		if r.RunSeq != runSeq {
			break
		}
		if r.ToolName != toolName {
			continue
		}
		if r.Succeeded {
			break
		}
		if r.ErrorCode == "repeated_failure" {
			continue
		}
		if r.ErrorFingerprint == fingerprint {
			streak++
		} else {
			break
		}
	}
	return streak
}

// IsAncestor reports whether candidateAncestorID is a direct or transitive parent of targetID.
func (l *ExecutionEvidenceLedger) IsAncestor(candidateAncestorID, targetID string) bool {
	if l == nil || candidateAncestorID == "" || targetID == "" || candidateAncestorID == targetID {
		return false
	}
	visited := map[string]bool{}
	queue := []string{targetID}
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		if visited[curr] {
			continue
		}
		visited[curr] = true
		node := l.Artifacts[curr]
		if node == nil {
			continue
		}
		for _, pid := range node.ParentArtifactIDs {
			if pid == candidateAncestorID {
				return true
			}
			if !visited[pid] {
				queue = append(queue, pid)
			}
		}
	}
	return false
}

// InvalidateArtifactSubgraph marks rootArtifactID and all downstream descendants as Stale via BFS.
func (l *ExecutionEvidenceLedger) InvalidateArtifactSubgraph(rootArtifactID, supersededBy, reason string) []string {
	if l == nil || rootArtifactID == "" || rootArtifactID == supersededBy {
		return nil
	}
	l.ensureMaps()
	children := map[string][]string{}
	for id, node := range l.Artifacts {
		if node == nil {
			continue
		}
		for _, pid := range node.ParentArtifactIDs {
			children[pid] = append(children[pid], id)
		}
	}
	visited := map[string]bool{}
	queue := []string{rootArtifactID}
	var invalidated []string
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		if visited[curr] || curr == supersededBy || l.IsAncestor(curr, supersededBy) {
			continue
		}
		visited[curr] = true
		if node := l.Artifacts[curr]; node != nil {
			if !node.Stale {
				node.Stale = true
				node.SupersededBy = supersededBy
				node.StaleReason = reason
				invalidated = append(invalidated, curr)
			}
		}
		for _, childID := range children[curr] {
			if !visited[childID] {
				queue = append(queue, childID)
			}
		}
	}
	sort.Strings(invalidated)
	return invalidated
}

// InvalidateManifestSubgraph cascades Stale across every artifact derived from oldManifestID.
func (l *ExecutionEvidenceLedger) InvalidateManifestSubgraph(oldManifestID, newManifestID, reason string) []string {
	if l == nil || oldManifestID == "" || oldManifestID == newManifestID {
		return nil
	}
	l.ensureMaps()
	var roots []string
	for id, node := range l.Artifacts {
		if node == nil {
			continue
		}
		for _, mid := range node.InputManifestIDs {
			if mid == oldManifestID {
				roots = append(roots, id)
				break
			}
		}
	}
	seen := map[string]bool{}
	var out []string
	for _, r := range roots {
		for _, inv := range l.InvalidateArtifactSubgraph(r, newManifestID, reason) {
			if !seen[inv] {
				seen[inv] = true
				out = append(out, inv)
			}
		}
	}
	sort.Strings(out)
	return out
}

// InvalidateSupersededSiblings applies a domain-supplied supersede predicate to mark older sibling branches Stale.
func (l *ExecutionEvidenceLedger) InvalidateSupersededSiblings(incoming *ArtifactNode, reason string, supersedes func(older, newer *ArtifactNode) bool) []string {
	if l == nil || incoming == nil || incoming.ArtifactID == "" || supersedes == nil {
		return nil
	}
	l.ensureMaps()
	var targets []string
	for id, node := range l.Artifacts {
		if node == nil || id == incoming.ArtifactID || node.Stale {
			continue
		}
		if node.Seq >= incoming.Seq && incoming.Seq > 0 {
			continue
		}
		if l.IsAncestor(id, incoming.ArtifactID) {
			continue
		}
		if supersedes(node, incoming) {
			targets = append(targets, id)
		}
	}
	seen := map[string]bool{}
	var out []string
	for _, t := range targets {
		for _, inv := range l.InvalidateArtifactSubgraph(t, incoming.ArtifactID, reason) {
			if !seen[inv] {
				seen[inv] = true
				out = append(out, inv)
			}
		}
	}
	sort.Strings(out)
	return out
}

// CorruptedActiveRunOutputs returns identifiers/paths of corrupted non-stale artifacts or files produced in runSeq
// (annotated with up to 5 non_finite_paths when available) that have not been overwritten by a clean subsequent write.
func (l *ExecutionEvidenceLedger) CorruptedActiveRunOutputs(runSeq int) []string {
	if l == nil {
		return nil
	}
	broken := map[string]string{}
	formatBrokenLabel := func(label string, paths []string) string {
		if len(paths) == 0 {
			return label
		}
		if len(paths) > 5 {
			paths = paths[:5]
		}
		return label + "（非有限值位置: " + strings.Join(paths, ", ") + "）"
	}
	for id, node := range l.Artifacts {
		if node == nil || node.RunSeq != runSeq || node.Stale {
			continue
		}
		if node.IsCorrupted() {
			broken[id] = formatBrokenLabel(id, node.NonFinitePaths)
		}
	}
	type fileStatus struct {
		corrupted bool
		paths     []string
	}
	latestPathStatus := map[string]fileStatus{}
	pathArtifact := map[string]string{}
	latestToolEnvelopeStatus := map[string]fileStatus{}
	for _, r := range l.Records {
		if r.RunSeq != runSeq {
			continue
		}
		if len(r.Integrity.CheckedFiles) == 0 && len(r.Lineage.ProducedArtifactIDs) == 0 {
			if r.Integrity.IsCorrupted() {
				latestToolEnvelopeStatus[r.ToolName] = fileStatus{corrupted: true, paths: r.Integrity.NonFinitePaths}
			} else if r.Succeeded {
				delete(latestToolEnvelopeStatus, r.ToolName)
			}
		}
		for _, f := range r.Integrity.CheckedFiles {
			key := f.Path
			if key == "" {
				key = f.ArtifactID
			}
			if key == "" {
				continue
			}
			if f.ArtifactID != "" {
				if node := l.Artifacts[f.ArtifactID]; node != nil && node.Stale {
					delete(latestPathStatus, key)
					continue
				}
				pathArtifact[key] = f.ArtifactID
			}
			nfPaths := f.NonFinitePaths
			if len(nfPaths) == 0 {
				nfPaths = r.Integrity.NonFinitePaths
			}
			latestPathStatus[key] = fileStatus{corrupted: f.IsCorrupted(), paths: nfPaths}
		}
	}
	for tool, st := range latestToolEnvelopeStatus {
		if st.corrupted {
			k := tool + ":corrupted_payload"
			broken[k] = formatBrokenLabel(k, st.paths)
		}
	}
	for key, st := range latestPathStatus {
		if !st.corrupted {
			if aid := pathArtifact[key]; aid != "" {
				delete(broken, aid)
			}
			continue
		}
		if aid := pathArtifact[key]; aid != "" {
			if len(st.paths) > 0 || broken[aid] == "" {
				broken[aid] = formatBrokenLabel(aid, st.paths)
			}
		} else {
			broken[key] = formatBrokenLabel(key, st.paths)
		}
	}
	if len(broken) == 0 {
		return nil
	}
	out := make([]string, 0, len(broken))
	for _, desc := range broken {
		out = append(out, desc)
	}
	sort.Strings(out)
	return out
}

// UnconsumedRunArtifactsByKind returns non-stale artifacts of kind produced in runSeq that no later tool consumed.
func (l *ExecutionEvidenceLedger) UnconsumedRunArtifactsByKind(runSeq int, kind string, consumerTools map[string]bool) []string {
	if l == nil {
		return nil
	}
	var candidates []*ArtifactNode
	for _, node := range l.Artifacts {
		if node != nil && node.RunSeq == runSeq && !node.Stale && node.Kind == kind {
			candidates = append(candidates, node)
		}
	}
	if len(candidates) == 0 {
		return nil
	}
	var unconsumed []string
	for _, cand := range candidates {
		consumed := false
		for _, other := range l.Artifacts {
			if other == nil || other.ArtifactID == cand.ArtifactID {
				continue
			}
			for _, pid := range other.ParentArtifactIDs {
				if pid == cand.ArtifactID {
					consumed = true
					break
				}
			}
			if consumed {
				break
			}
		}
		if !consumed {
			for _, rec := range l.Records {
				if rec.Seq <= cand.Seq || !rec.Succeeded {
					continue
				}
				for _, inID := range rec.Lineage.InputArtifactIDs {
					if inID == cand.ArtifactID {
						consumed = true
						break
					}
				}
				if consumed || consumerTools[rec.ToolName] {
					consumed = true
					break
				}
			}
		}
		if !consumed {
			unconsumed = append(unconsumed, cand.ArtifactID)
		}
	}
	sort.Strings(unconsumed)
	return unconsumed
}

// ExtractAndStripEvidence parses the top-level "execution_evidence" envelope (if present)
// and removes it from the model-facing JSON payload to save context tokens.
// When absent (e.g. legacy or mock tool responses), it synthesizes fallback evidence from standard artifact fields.
func ExtractAndStripEvidence(toolName string, callArgs, rawResult json.RawMessage, isErr bool) (*ExecutionEvidenceEnvelope, []*ArtifactNode, json.RawMessage) {
	var fields map[string]json.RawMessage
	if json.Unmarshal(rawResult, &fields) != nil || fields == nil {
		return nil, nil, rawResult
	}
	var env *ExecutionEvidenceEnvelope
	stripped := rawResult
	if rawEnv, exists := fields["execution_evidence"]; exists {
		var parsed ExecutionEvidenceEnvelope
		if json.Unmarshal(rawEnv, &parsed) == nil {
			env = &parsed
		}
		delete(fields, "execution_evidence")
		if b, err := json.Marshal(fields); err == nil {
			stripped = b
		}
	}
	nodes := extractArtifactNodesFromResult(toolName, callArgs, fields, env)
	if env == nil {
		env = synthesizeFallbackEvidence(toolName, callArgs, fields, nodes, !isErr)
	}
	return env, nodes, stripped
}

func extractArtifactNodesFromResult(toolName string, callArgs json.RawMessage, fields map[string]json.RawMessage, env *ExecutionEvidenceEnvelope) []*ArtifactNode {
	var items []json.RawMessage
	if raw, ok := fields["artifact"]; ok && len(raw) > 2 && string(raw) != "null" {
		items = append(items, raw)
	}
	if raw, ok := fields["artifacts"]; ok && len(raw) > 2 {
		var list []json.RawMessage
		if json.Unmarshal(raw, &list) == nil {
			items = append(items, list...)
		}
	}
	fileByArt := map[string]CheckedFileEvidence{}
	if env != nil {
		for _, f := range env.Integrity.CheckedFiles {
			if f.ArtifactID != "" {
				fileByArt[f.ArtifactID] = f
			}
		}
	}
	var topSummary json.RawMessage
	if s, ok := fields["summary"]; ok {
		topSummary = s
	}
	seen := map[string]bool{}
	var out []*ArtifactNode
	for _, item := range items {
		var rec struct {
			ID                string          `json:"artifact_id"`
			Kind              string          `json:"kind"`
			URI               string          `json:"uri"`
			SourceManifestIDs []string        `json:"source_manifest_ids"`
			ParentArtifactIDs []string        `json:"parent_artifact_ids"`
			TimeRangeS        []float64       `json:"time_range_s"`
			Summary           json.RawMessage `json:"summary"`
		}
		if json.Unmarshal(item, &rec) != nil || rec.ID == "" || seen[rec.ID] {
			continue
		}
		seen[rec.ID] = true
		node := &ArtifactNode{
			ArtifactID:        rec.ID,
			Kind:              rec.Kind,
			URI:               rec.URI,
			ProducerTool:      toolName,
			InputManifestIDs:  rec.SourceManifestIDs,
			ParentArtifactIDs: rec.ParentArtifactIDs,
			ObservedRangeS:    rec.TimeRangeS,
		}
		if len(node.InputManifestIDs) == 0 && len(node.ParentArtifactIDs) == 0 {
			inMan, inArt := extractInputIDsFromArgs(callArgs)
			node.InputManifestIDs = inMan
			node.ParentArtifactIDs = inArt
		}
		applySummaryIntegrity(node, rec.Summary)
		if node.AllFinite == nil && len(items) == 1 && len(topSummary) > 2 {
			applySummaryIntegrity(node, topSummary)
		}
		if cf, ok := fileByArt[rec.ID]; ok {
			if cf.Finite != nil {
				v := *cf.Finite
				node.AllFinite = &v
			}
			if cf.EmptyPayload {
				node.EmptyPayload = true
			}
			if cf.NullNumericCount > node.NullNumericCount {
				node.NullNumericCount = cf.NullNumericCount
			}
			if len(cf.NonFinitePaths) > 0 {
				node.NonFinitePaths = cf.NonFinitePaths
			}
		}
		out = append(out, node)
	}
	return out
}

func applySummaryIntegrity(node *ArtifactNode, rawSummary json.RawMessage) {
	if len(rawSummary) <= 2 {
		return
	}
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
	if json.Unmarshal(rawSummary, &sum) != nil {
		return
	}
	if sum.SavedChecks != nil && sum.SavedChecks.Finite != nil {
		v := *sum.SavedChecks.Finite
		node.AllFinite = &v
	}
	if sum.Inspection != nil {
		if sum.Inspection.Finite != nil {
			v := *sum.Inspection.Finite
			node.AllFinite = &v
		}
		if sum.Inspection.EmptyFile || sum.Inspection.EmptyPayload {
			node.EmptyPayload = true
		}
		if sum.Inspection.NullNumericCount > node.NullNumericCount {
			node.NullNumericCount = sum.Inspection.NullNumericCount
		}
		if sum.Inspection.HasNullNumerics && node.NullNumericCount == 0 {
			node.NullNumericCount = 1
		}
		if len(sum.Inspection.NonFinitePaths) > 0 {
			node.NonFinitePaths = sum.Inspection.NonFinitePaths
		}
	}
	if sum.Integrity != nil {
		if sum.Integrity.AllFinite != nil {
			v := *sum.Integrity.AllFinite
			node.AllFinite = &v
		} else if sum.Integrity.Finite != nil {
			v := *sum.Integrity.Finite
			node.AllFinite = &v
		}
		if sum.Integrity.EmptyPayload {
			node.EmptyPayload = true
		}
		if sum.Integrity.NullNumericCount > node.NullNumericCount {
			node.NullNumericCount = sum.Integrity.NullNumericCount
		}
		if len(sum.Integrity.NonFinitePaths) > 0 && len(node.NonFinitePaths) == 0 {
			node.NonFinitePaths = sum.Integrity.NonFinitePaths
		}
	}
}

func synthesizeFallbackEvidence(toolName string, callArgs json.RawMessage, fields map[string]json.RawMessage, nodes []*ArtifactNode, succeeded bool) *ExecutionEvidenceEnvelope {
	inMan, inArt := extractInputIDsFromArgs(callArgs)
	var prodArt, prodMan []string
	var allFinite *bool
	emptyPayload := false
	nullCount := 0
	for _, n := range nodes {
		prodArt = append(prodArt, n.ArtifactID)
		if n.AllFinite != nil {
			if allFinite == nil {
				v := *n.AllFinite
				allFinite = &v
			} else if !*n.AllFinite {
				v := false
				allFinite = &v
			}
		}
		if n.EmptyPayload {
			emptyPayload = true
		}
		nullCount += n.NullNumericCount
	}
	if rawMan, ok := fields["manifest"]; ok && len(rawMan) > 2 {
		var m struct {
			ID string `json:"manifest_id"`
		}
		if json.Unmarshal(rawMan, &m) == nil && m.ID != "" {
			prodMan = append(prodMan, m.ID)
		}
	}
	return &ExecutionEvidenceEnvelope{
		Tool:      toolName,
		Succeeded: succeeded,
		Lineage: EvidenceLineage{
			InputManifestIDs:    inMan,
			InputArtifactIDs:    inArt,
			ProducedManifestIDs: prodMan,
			ProducedArtifactIDs: prodArt,
		},
		Integrity: EvidenceIntegrity{
			AllFinite:        allFinite,
			EmptyPayload:     emptyPayload,
			NullNumericCount: nullCount,
		},
	}
}

func extractInputIDsFromArgs(callArgs json.RawMessage) (manifests, artifacts []string) {
	var m map[string]any
	if json.Unmarshal(callArgs, &m) != nil {
		return nil, nil
	}
	seenM, seenA := map[string]bool{}, map[string]bool{}
	for _, key := range []string{"manifest_id", "source_id", "windows_id", "features_id", "artifact_id", "video_manifest_id"} {
		val, ok := m[key].(string)
		if !ok || val == "" {
			continue
		}
		switch {
		case strings.HasPrefix(val, "art_"):
			if !seenA[val] {
				seenA[val] = true
				artifacts = append(artifacts, val)
			}
		case strings.HasPrefix(val, "sig_") || strings.HasPrefix(val, "vid_") || strings.HasPrefix(val, "img_") || strings.HasPrefix(val, "doc_"):
			if !seenM[val] {
				seenM[val] = true
				manifests = append(manifests, val)
			}
		}
	}
	return manifests, artifacts
}
