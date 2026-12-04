package agent

import (
	"encoding/json"

	"eegagent/gateway/internal/contracts"
	"eegagent/gateway/internal/domain/eeg"
)

// Type aliases preserve 100% compatibility with existing callers and tests while delegating to domain/eeg.
type PreprocessRequirements = eeg.PreprocessRequirements
type PreprocessState = eeg.PreprocessGoal

func (s *Session) beginPreprocessRequest(text string) {
	s.CurrentUserRequest = text
	s.PreprocessRequest = text
	s.Preprocessing = nil
	s.CompletionFailure = ""
	if s.DomainState != nil {
		delete(s.DomainState, eeg.DomainStateKeyPreprocess)
	}
}

// LoadPreprocessDomainState reads the EEG preprocessing state from DomainState,
// synchronizing any directly populated s.Preprocessing slice from legacy callers/tests.
func (s *Session) LoadPreprocessDomainState() *eeg.PreprocessDomainState {
	var st eeg.PreprocessDomainState
	hasStored := s.GetDomainState(eeg.DomainStateKeyPreprocess, &st)
	if len(s.Preprocessing) > 0 {
		st.Goals = s.Preprocessing
	} else if hasStored && len(st.Goals) > 0 {
		s.Preprocessing = st.Goals
	}
	return &st
}

// SavePreprocessDomainState persists the EEG preprocessing state into DomainState and mirrors Goals onto s.Preprocessing.
func (s *Session) SavePreprocessDomainState(st *eeg.PreprocessDomainState) {
	if st == nil {
		s.Preprocessing = nil
		if s.DomainState != nil {
			delete(s.DomainState, eeg.DomainStateKeyPreprocess)
		}
		return
	}
	s.Preprocessing = st.Goals
	s.SetDomainState(eeg.DomainStateKeyPreprocess, st)
}

func preprocessingContext(s *Session) string {
	st := s.LoadPreprocessDomainState()
	return eeg.RenderContractContext(st.Goals)
}

func preprocessingSchema(_ json.RawMessage) json.RawMessage {
	return json.RawMessage(contracts.PreprocessPlanSchema)
}

func (s *Session) preprocessingProblems() []string {
	return s.LoadPreprocessDomainState().FormatProblems()
}
