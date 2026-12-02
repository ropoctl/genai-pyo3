//! Decision-model client and types, backed by the [`sysone`](https://github.com/zcoder-run/rust-sysone) crate.
//!
//! Supports both decision-model wire formats exposed by `sysone`:
//! - **Jev / System One** (`POST /v1/systemone`, default `jev-latest`)
//! - **OpenAI Decisions** (`POST /v1/decisions`, default `gpt-6-luna`)

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PySequence, PyString};
use pythonize::depythonize;
use reqwest::header::{HeaderName, HeaderValue};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;
use sysone::{
    AdapterKind as SysOneAdapterKind, Answer, ChoiceAnswer, ChoiceQuestion, Client as SysOneClient,
    NoulAnswer, NoulQuestion, QKey, Question, Request as SysOneRequest, Response as SysOneResponse,
    ScoreAnswer, ScoreQuestion,
};

use crate::client::{DEFAULT_CONNECT_TIMEOUT_SECONDS, block_on_shared_runtime};
use crate::convert::json_value_to_py;
use crate::errors::sysone_to_py_err;
use crate::target::EndpointLike;

// region: --- Adapter kind

/// Which decision-model wire protocol to speak (`"jev"` or `"openai"`).
#[pyclass(name = "DecisionAdapterKind", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub(crate) struct PyDecisionAdapterKind {
    pub(crate) inner: SysOneAdapterKind,
}

#[pymethods]
impl PyDecisionAdapterKind {
    /// Parse a decision adapter name, case-insensitively (`"jev"`, `"openai"`).
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        Ok(Self {
            inner: parse_decision_adapter_kind(name)?,
        })
    }

    /// Every built-in decision adapter kind.
    #[staticmethod]
    fn all() -> Vec<Self> {
        vec![
            Self {
                inner: SysOneAdapterKind::Jev,
            },
            Self {
                inner: SysOneAdapterKind::OpenAi,
            },
        ]
    }

    /// Canonical lowercase name, accepted back by `DecisionAdapterKind(...)`.
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.as_str()
    }

    /// Default endpoint URL for this adapter.
    #[getter]
    fn default_endpoint(&self) -> &'static str {
        self.inner.default_endpoint()
    }

    /// Default model name for this adapter.
    #[getter]
    fn default_model(&self) -> &'static str {
        self.inner.default_model()
    }

    /// Environment variable read for the API key when none is configured.
    #[getter]
    fn default_key_env_name(&self) -> &'static str {
        self.inner.api_key_env_var()
    }

    fn __str__(&self) -> &'static str {
        self.inner.as_str()
    }

    fn __repr__(&self) -> String {
        format!("DecisionAdapterKind({:?})", self.inner.as_str())
    }

    fn __richcmp__(&self, other: &Self, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.inner == other.inner),
            CompareOp::Ne => Ok(self.inner != other.inner),
            _ => Err(PyValueError::new_err(
                "DecisionAdapterKind supports only == and != comparisons",
            )),
        }
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }
}

/// A `str` or a `DecisionAdapterKind`, wherever a decision adapter is named.
#[derive(FromPyObject)]
pub(crate) enum DecisionAdapterKindLike {
    Kind(PyDecisionAdapterKind),
    Name(String),
}

impl DecisionAdapterKindLike {
    pub(crate) fn resolve(self) -> PyResult<SysOneAdapterKind> {
        match self {
            DecisionAdapterKindLike::Kind(kind) => Ok(kind.inner),
            DecisionAdapterKindLike::Name(name) => parse_decision_adapter_kind(&name),
        }
    }
}

pub(crate) fn parse_decision_adapter_kind(name: &str) -> PyResult<SysOneAdapterKind> {
    name.parse::<SysOneAdapterKind>().map_err(|_| {
        PyValueError::new_err(format!(
            "invalid decision adapter {name:?}. expected one of: jev, openai"
        ))
    })
}

// endregion: --- Adapter kind

// region: --- Questions & Request

/// Extract a question key (`str` or non-negative `int`) into a `sysone::QKey`.
fn extract_qkey(obj: &Bound<'_, PyAny>) -> PyResult<QKey> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "question key must be a str or non-negative int, not bool",
        ));
    }
    if let Ok(name) = obj.extract::<String>() {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("question key cannot be empty"));
        }
        return Ok(QKey::Name(name));
    }
    if let Ok(idx) = obj.extract::<isize>() {
        if idx < 0 {
            return Err(PyValueError::new_err(format!(
                "question index must be non-negative, got {idx}"
            )));
        }
        return Ok(QKey::Idx(idx as usize));
    }
    Err(PyTypeError::new_err(
        "question key must be a str or non-negative int",
    ))
}

fn depythonize_json(obj: &Bound<'_, PyAny>, field_name: &str) -> PyResult<serde_json::Value> {
    depythonize(obj).map_err(|err| {
        PyValueError::new_err(format!("{field_name} must be JSON-compatible: {err}"))
    })
}

fn extract_criteria_entries(
    obj: &Bound<'_, PyAny>,
    field_name: &str,
) -> PyResult<Vec<(QKey, serde_json::Value)>> {
    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{field_name} must be a dict mapping keys to values"
        ))
    })?;
    let mut entries = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let key = extract_qkey(&k)?;
        let value = depythonize_json(&v, field_name)?;
        entries.push((key, value));
    }
    Ok(entries)
}

/// A typed decision question (`noul`, `choice`, or `score`).
#[pyclass(name = "DecisionQuestion", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDecisionQuestion {
    pub(crate) inner: Question,
}

#[pymethods]
impl PyDecisionQuestion {
    /// A yes/no (`noul` / `predicate`) question returning the probability of true.
    #[staticmethod]
    #[pyo3(signature = (instructions, *, criteria = None, true_criteria = None, false_criteria = None))]
    fn noul(
        instructions: Bound<'_, PyAny>,
        criteria: Option<Bound<'_, PyAny>>,
        true_criteria: Option<Bound<'_, PyAny>>,
        false_criteria: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let instructions = depythonize_json(&instructions, "instructions")?;
        let mut q = NoulQuestion::new(instructions);
        if let Some(criteria_obj) = criteria {
            q = q.extend_criteria(extract_criteria_entries(&criteria_obj, "criteria")?);
        }
        if let Some(true_obj) = true_criteria {
            q = q.with_true(depythonize_json(&true_obj, "true_criteria")?);
        }
        if let Some(false_obj) = false_criteria {
            q = q.with_false(depythonize_json(&false_obj, "false_criteria")?);
        }
        Ok(Self {
            inner: Question::Noul(q),
        })
    }

    /// A categorical choice question selecting one option from `criteria`.
    #[staticmethod]
    #[pyo3(signature = (instructions, criteria = None))]
    fn choice(
        instructions: Bound<'_, PyAny>,
        criteria: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let instructions = depythonize_json(&instructions, "instructions")?;
        let mut q = ChoiceQuestion::new(instructions);
        if let Some(criteria_obj) = criteria {
            q = q.extend_criteria(extract_criteria_entries(&criteria_obj, "criteria")?);
        }
        Ok(Self {
            inner: Question::Choice(q),
        })
    }

    /// An ordinal score question over ordered `levels` or keyed `criteria`.
    #[staticmethod]
    #[pyo3(signature = (instructions, *, levels = None, criteria = None))]
    fn score(
        instructions: Bound<'_, PyAny>,
        levels: Option<Bound<'_, PyAny>>,
        criteria: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if levels.is_some() && criteria.is_some() {
            return Err(PyValueError::new_err(
                "pass either levels or criteria, not both",
            ));
        }
        let instructions = depythonize_json(&instructions, "instructions")?;
        let mut q = ScoreQuestion::new(instructions);
        if let Some(levels_obj) = levels {
            q = q.extend_levels(extract_levels(&levels_obj, "levels")?);
        } else if let Some(criteria_obj) = criteria {
            if criteria_obj.is_instance_of::<PyDict>() {
                q = q.extend_criteria(extract_criteria_entries(&criteria_obj, "criteria")?);
            } else {
                q = q.extend_levels(extract_levels(&criteria_obj, "criteria")?);
            }
        }
        Ok(Self {
            inner: Question::Score(q),
        })
    }

    /// Question kind: `"noul"`, `"choice"`, or `"score"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            Question::Noul(_) => "noul",
            Question::Choice(_) => "choice",
            Question::Score(_) => "score",
        }
    }

    /// Instructions passed to the decision model (string or structured JSON value).
    #[getter]
    fn instructions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = match &self.inner {
            Question::Noul(q) => q.instructions(),
            Question::Choice(q) => q.instructions(),
            Question::Score(q) => q.instructions(),
        };
        json_value_to_py(py, value)
    }

    /// Criteria / levels in wire form, or `None` when omitted.
    #[getter]
    fn criteria(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let serialized = serde_json::to_value(&self.inner)
            .map_err(|err| PyValueError::new_err(format!("failed to serialize question: {err}")))?;
        match serialized.get("criteria") {
            Some(value) => json_value_to_py(py, value),
            None => Ok(py.None()),
        }
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = serde_json::to_value(&self.inner)
            .map_err(|err| PyValueError::new_err(format!("failed to serialize question: {err}")))?;
        json_value_to_py(py, &value)
    }

    fn __repr__(&self) -> String {
        let instructions = match &self.inner {
            Question::Noul(q) => q.instructions(),
            Question::Choice(q) => q.instructions(),
            Question::Score(q) => q.instructions(),
        };
        format!(
            "DecisionQuestion(kind={:?}, instructions={})",
            self.kind(),
            instructions
        )
    }
}

fn extract_levels(obj: &Bound<'_, PyAny>, field_name: &str) -> PyResult<Vec<serde_json::Value>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{field_name} must be a sequence of level values, not str/bytes"
        )));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err(format!("{field_name} must be a sequence of level values"))
    })?;
    let len = seq.len()?;
    let mut values = Vec::with_capacity(len);
    for idx in 0..len {
        let item = seq.get_item(idx)?;
        values.push(depythonize_json(&item, field_name)?);
    }
    Ok(values)
}

/// Accept a `DecisionQuestion` pyclass or a dict matching `DecisionQuestionDict`.
pub(crate) fn coerce_decision_question(obj: &Bound<'_, PyAny>) -> PyResult<Question> {
    if let Ok(typed) = obj.extract::<PyDecisionQuestion>() {
        return Ok(typed.inner);
    }
    let value: serde_json::Value = depythonize(obj).map_err(|err| {
        PyValueError::new_err(format!(
            "question must be a DecisionQuestion or a JSON-compatible dict: {err}"
        ))
    })?;
    let Some(map) = value.as_object() else {
        return Err(PyValueError::new_err(
            "question must be a DecisionQuestion or a dict with 'type' and 'instructions'",
        ));
    };
    let Some(kind) = map.get("type").and_then(serde_json::Value::as_str) else {
        return Err(PyValueError::new_err(
            "question dict must include 'type' ('noul', 'choice', or 'score')",
        ));
    };
    if !matches!(kind, "noul" | "choice" | "score") {
        return Err(PyValueError::new_err(format!(
            "invalid question type {kind:?}. expected one of: noul, choice, score"
        )));
    }
    if !map.contains_key("instructions") {
        return Err(PyValueError::new_err(
            "question dict must include 'instructions'",
        ));
    }
    serde_json::from_value::<Question>(value)
        .map_err(|err| PyValueError::new_err(format!("question dict does not match schema: {err}")))
}

fn extract_questions_into(
    mut req: SysOneRequest,
    questions: &Bound<'_, PyAny>,
) -> PyResult<SysOneRequest> {
    if let Ok(dict) = questions.cast::<PyDict>() {
        for (k, v) in dict.iter() {
            let key = extract_qkey(&k)?;
            let question = coerce_decision_question(&v)?;
            req = req.append_question(key, question);
        }
        return Ok(req);
    }
    if questions.is_instance_of::<PyString>() || questions.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "questions must be a dict or sequence of (key, question) pairs",
        ));
    }
    let seq = questions.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err("questions must be a dict or sequence of (key, question) pairs")
    })?;
    let len = seq.len()?;
    for idx in 0..len {
        let pair = seq.get_item(idx)?;
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "questions[{idx}] must be a (key, question) 2-tuple"
            ))
        })?;
        let key = extract_qkey(&k)?;
        let question = coerce_decision_question(&v)?;
        req = req.append_question(key, question);
    }
    Ok(req)
}

/// A decision request: shared `state` plus a set of typed `questions`.
#[pyclass(name = "DecisionRequest", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDecisionRequest {
    pub(crate) inner: SysOneRequest,
}

#[pymethods]
impl PyDecisionRequest {
    #[new]
    #[pyo3(signature = (state, questions = None))]
    fn new(state: Bound<'_, PyAny>, questions: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        let state_val = depythonize_json(&state, "state")?;
        let mut inner = SysOneRequest::from_state(state_val);
        if let Some(questions_obj) = questions {
            inner = extract_questions_into(inner, &questions_obj)?;
        }
        Ok(Self { inner })
    }

    /// Add (or replace) a question in place and return `self` for chaining.
    fn with_question<'py>(
        mut slf: PyRefMut<'py, Self>,
        key: Bound<'py, PyAny>,
        question: Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let qkey = extract_qkey(&key)?;
        let question = coerce_decision_question(&question)?;
        let next = std::mem::take(&mut slf.inner).append_question(qkey, question);
        slf.inner = next;
        Ok(slf)
    }

    /// Add (or replace) a question in place.
    fn add_question(&mut self, key: Bound<'_, PyAny>, question: Bound<'_, PyAny>) -> PyResult<()> {
        let qkey = extract_qkey(&key)?;
        let question = coerce_decision_question(&question)?;
        let next = std::mem::take(&mut self.inner).append_question(qkey, question);
        self.inner = next;
        Ok(())
    }

    #[getter]
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        json_value_to_py(py, self.inner.state())
    }

    #[setter]
    fn set_state(&mut self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.state = depythonize_json(&value, "state")?;
        Ok(())
    }

    /// Questions keyed by their wire name (`"q0"` for index 0, or the string key).
    #[getter]
    fn questions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, question) in self.inner.questions() {
            dict.set_item(
                key.wire(),
                PyDecisionQuestion {
                    inner: question.clone(),
                },
            )?;
        }
        Ok(dict)
    }

    /// Look up one question by key (`str` or `int`).
    fn question(&self, key: Bound<'_, PyAny>) -> PyResult<Option<PyDecisionQuestion>> {
        let qkey = extract_qkey(&key)?;
        Ok(self
            .inner
            .question(qkey)
            .cloned()
            .map(|inner| PyDecisionQuestion { inner }))
    }

    fn question_count(&self) -> usize {
        self.inner.questions().len()
    }

    fn __len__(&self) -> usize {
        self.inner.questions().len()
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = serde_json::to_value(&self.inner)
            .map_err(|err| PyValueError::new_err(format!("failed to serialize request: {err}")))?;
        json_value_to_py(py, &value)
    }

    fn __repr__(&self) -> String {
        format!(
            "DecisionRequest(questions={})",
            self.inner.questions().len()
        )
    }
}

/// Accept a `DecisionRequest` pyclass or a dict `{"state": ..., "questions": ...}`.
pub(crate) fn coerce_decision_request(obj: Bound<'_, PyAny>) -> PyResult<SysOneRequest> {
    if let Ok(typed) = obj.extract::<PyDecisionRequest>() {
        return Ok(typed.inner);
    }
    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyValueError::new_err("decision request must be a DecisionRequest or a dict")
    })?;
    let Some(state_obj) = dict.get_item("state")? else {
        return Err(PyValueError::new_err(
            "decision request dict must include 'state'",
        ));
    };
    let state = depythonize_json(&state_obj, "state")?;
    let mut req = SysOneRequest::from_state(state);
    if let Some(questions_obj) = dict.get_item("questions")?
        && !questions_obj.is_none()
    {
        req = extract_questions_into(req, &questions_obj)?;
    }
    Ok(req)
}

// endregion: --- Questions & Request

// region: --- Answers & Response

/// Answer to a `noul` (yes/no predicate) question.
#[pyclass(name = "NoulAnswer", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyNoulAnswer {
    #[pyo3(get)]
    noul: f64,
}

#[pymethods]
impl PyNoulAnswer {
    #[getter]
    fn kind(&self) -> &'static str {
        "noul"
    }

    /// Alias for `noul`: probability in `[0, 1]` that the predicate holds.
    #[getter]
    fn probability(&self) -> f64 {
        self.noul
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("type", "noul")?;
        dict.set_item("noul", self.noul)?;
        Ok(dict.into_any())
    }

    fn __repr__(&self) -> String {
        format!("NoulAnswer(noul={})", self.noul)
    }
}

/// Answer to a `choice` question.
#[pyclass(name = "ChoiceAnswer", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyChoiceAnswer {
    #[pyo3(get)]
    choice: String,
    #[pyo3(get)]
    confidence: f64,
    #[pyo3(get)]
    probabilities: HashMap<String, f64>,
}

#[pymethods]
impl PyChoiceAnswer {
    #[getter]
    fn kind(&self) -> &'static str {
        "choice"
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("type", "choice")?;
        dict.set_item("choice", self.choice.clone())?;
        dict.set_item("confidence", self.confidence)?;
        dict.set_item("probabilities", self.probabilities.clone())?;
        Ok(dict.into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "ChoiceAnswer(choice={:?}, confidence={})",
            self.choice, self.confidence
        )
    }
}

/// Answer to a `score` question.
#[pyclass(name = "ScoreAnswer", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyScoreAnswer {
    #[pyo3(get)]
    score: f64,
    #[pyo3(get)]
    confidence: f64,
    #[pyo3(get)]
    probabilities: HashMap<String, f64>,
    #[pyo3(get)]
    legend: HashMap<String, String>,
}

#[pymethods]
impl PyScoreAnswer {
    #[getter]
    fn kind(&self) -> &'static str {
        "score"
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("type", "score")?;
        dict.set_item("score", self.score)?;
        dict.set_item("confidence", self.confidence)?;
        dict.set_item("probabilities", self.probabilities.clone())?;
        dict.set_item("legend", self.legend.clone())?;
        Ok(dict.into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "ScoreAnswer(score={}, confidence={})",
            self.score, self.confidence
        )
    }
}

fn answer_to_py(py: Python<'_>, answer: &Answer) -> PyResult<Py<PyAny>> {
    match answer {
        Answer::Noul(NoulAnswer { noul }) => {
            Ok(Py::new(py, PyNoulAnswer { noul: *noul })?.into_any())
        }
        Answer::Choice(ChoiceAnswer {
            choice,
            confidence,
            probabilities,
        }) => Ok(Py::new(
            py,
            PyChoiceAnswer {
                choice: choice.clone(),
                confidence: *confidence,
                probabilities: probabilities.clone(),
            },
        )?
        .into_any()),
        Answer::Score(ScoreAnswer {
            score,
            confidence,
            probabilities,
            legend,
        }) => Ok(Py::new(
            py,
            PyScoreAnswer {
                score: *score,
                confidence: *confidence,
                probabilities: probabilities.clone(),
                legend: legend.clone(),
            },
        )?
        .into_any()),
    }
}

fn answer_to_dict<'py>(py: Python<'py>, answer: &Answer) -> PyResult<Bound<'py, PyAny>> {
    match answer {
        Answer::Noul(NoulAnswer { noul }) => PyNoulAnswer { noul: *noul }.to_dict(py),
        Answer::Choice(ChoiceAnswer {
            choice,
            confidence,
            probabilities,
        }) => PyChoiceAnswer {
            choice: choice.clone(),
            confidence: *confidence,
            probabilities: probabilities.clone(),
        }
        .to_dict(py),
        Answer::Score(ScoreAnswer {
            score,
            confidence,
            probabilities,
            legend,
        }) => PyScoreAnswer {
            score: *score,
            confidence: *confidence,
            probabilities: probabilities.clone(),
            legend: legend.clone(),
        }
        .to_dict(py),
    }
}

/// Typed response returned by [`PyDecisionClient`].
#[pyclass(name = "DecisionResponse", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDecisionResponse {
    inner: SysOneResponse,
}

#[pymethods]
impl PyDecisionResponse {
    #[getter]
    fn model(&self) -> String {
        self.inner.model.clone()
    }

    #[getter]
    fn input_tokens(&self) -> u64 {
        self.inner.input_tokens
    }

    #[getter]
    fn output_tokens(&self) -> u64 {
        self.inner.output_tokens
    }

    /// Client-computed USD cost for models with known pricing (`jev*`, `gpt-6-luna*`),
    /// or `None` for unknown model names.
    #[getter]
    fn cost(&self) -> Option<f64> {
        self.inner.cost
    }

    /// Answers keyed by wire key (`"q0"` for index 0, or the string key).
    #[getter]
    fn answers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, answer) in &self.inner.answers {
            dict.set_item(key.wire(), answer_to_py(py, answer)?)?;
        }
        Ok(dict)
    }

    /// Look up one answer by key (`str` or `int`), returning `None` when absent.
    fn answer(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
        let qkey = extract_qkey(&key)?;
        let found = self
            .inner
            .answers
            .iter()
            .find_map(|(k, a)| (k == &qkey || k.wire() == qkey.wire()).then_some(a));
        match found {
            Some(answer) => Ok(Some(answer_to_py(py, answer)?)),
            None => Ok(None),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.answers.len()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("model", self.inner.model.clone())?;
        let answers = PyDict::new(py);
        for (key, answer) in &self.inner.answers {
            answers.set_item(key.wire(), answer_to_dict(py, answer)?)?;
        }
        dict.set_item("answers", answers)?;
        dict.set_item("input_tokens", self.inner.input_tokens)?;
        dict.set_item("output_tokens", self.inner.output_tokens)?;
        dict.set_item("cost", self.inner.cost)?;
        Ok(dict.into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "DecisionResponse(model={:?}, answers={}, input_tokens={})",
            self.inner.model,
            self.inner.answers.len(),
            self.inner.input_tokens
        )
    }
}

// endregion: --- Answers & Response

// region: --- Client & Builder

fn parse_duration(secs: f64, name: &str) -> PyResult<Duration> {
    if !secs.is_finite() || secs < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a non-negative finite number, got {secs}"
        )));
    }
    Ok(Duration::from_secs_f64(secs))
}

fn validate_header(name: &str, value: &str) -> PyResult<()> {
    HeaderName::from_bytes(name.as_bytes())
        .map_err(|err| PyValueError::new_err(format!("invalid header name {name:?}: {err}")))?;
    HeaderValue::from_str(value).map_err(|err| {
        PyValueError::new_err(format!("invalid header value for {name:?}: {err}"))
    })?;
    Ok(())
}

/// Chainable configuration for a [`PyDecisionClient`].
///
/// Building does not consume the builder — it can be reused to produce
/// several clients.
#[pyclass(name = "DecisionClientBuilder")]
#[derive(Default)]
pub(crate) struct PyDecisionClientBuilder {
    adapter_kind: Option<SysOneAdapterKind>,
    endpoint: Option<String>,
    model: Option<String>,
    api_key: Option<String>,
    extra_headers: Vec<(String, String)>,
    connect_timeout_seconds: Option<f64>,
    read_timeout_seconds: Option<f64>,
    total_timeout_seconds: Option<f64>,
    timeouts_configured: bool,
    proxy_url: Option<String>,
    proxy_scheme: String,
    gzip: Option<bool>,
    tcp_nodelay: Option<bool>,
}

#[pymethods]
impl PyDecisionClientBuilder {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Choose the wire format: `"jev"` (default, `/v1/systemone`) or
    /// `"openai"` (`/v1/decisions`).
    fn adapter_kind<'py>(
        mut slf: PyRefMut<'py, Self>,
        adapter_kind: DecisionAdapterKindLike,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.adapter_kind = Some(adapter_kind.resolve()?);
        Ok(slf)
    }

    /// Override the endpoint URL (e.g. a local server or gateway route).
    fn endpoint<'py>(
        mut slf: PyRefMut<'py, Self>,
        endpoint: EndpointLike,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.endpoint = Some(endpoint.resolve()?.base_url().to_string());
        Ok(slf)
    }

    /// Override the model name (defaults to `jev-latest` or `gpt-6-luna`).
    fn model<'py>(mut slf: PyRefMut<'py, Self>, model: String) -> PyResult<PyRefMut<'py, Self>> {
        let trimmed = model.trim();
        if trimmed.is_empty() {
            return Err(PyValueError::new_err("model name cannot be empty"));
        }
        slf.model = Some(trimmed.to_string());
        Ok(slf)
    }

    /// Set a literal API key (otherwise read from `TYPESAFE_API_KEY` or `OPENAI_API_KEY`).
    fn api_key(mut slf: PyRefMut<'_, Self>, api_key: String) -> PyRefMut<'_, Self> {
        slf.api_key = Some(api_key);
        slf
    }

    /// Append one header sent with every decision request.
    fn header<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        value: String,
    ) -> PyResult<PyRefMut<'py, Self>> {
        validate_header(&name, &value)?;
        slf.extra_headers.push((name, value));
        Ok(slf)
    }

    /// Set headers sent with every decision request.
    fn default_headers<'py>(
        mut slf: PyRefMut<'py, Self>,
        headers: HashMap<String, String>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mut validated = Vec::with_capacity(headers.len());
        for (name, value) in headers {
            validate_header(&name, &value)?;
            validated.push((name, value));
        }
        slf.extra_headers = validated;
        Ok(slf)
    }

    /// Replace the whole timeout configuration (connect defaults to 30s).
    #[pyo3(signature = (
        *,
        connect_seconds = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        read_seconds = None,
        total_seconds = None,
    ))]
    fn timeouts<'py>(
        mut slf: PyRefMut<'py, Self>,
        connect_seconds: Option<f64>,
        read_seconds: Option<f64>,
        total_seconds: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Some(secs) = connect_seconds {
            parse_duration(secs, "connect_seconds")?;
        }
        if let Some(secs) = read_seconds {
            parse_duration(secs, "read_seconds")?;
        }
        if let Some(secs) = total_seconds {
            parse_duration(secs, "total_seconds")?;
        }
        slf.connect_timeout_seconds = connect_seconds;
        slf.read_timeout_seconds = read_seconds;
        slf.total_timeout_seconds = total_seconds;
        slf.timeouts_configured = true;
        Ok(slf)
    }

    /// Route requests through an HTTP proxy.
    #[pyo3(signature = (url, *, scheme = "all"))]
    fn proxy<'py>(
        mut slf: PyRefMut<'py, Self>,
        url: String,
        scheme: &str,
    ) -> PyResult<PyRefMut<'py, Self>> {
        match scheme {
            "all" | "http" | "https" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid proxy scheme {other:?}. expected one of: all, http, https"
                )));
            }
        }
        slf.proxy_url = Some(url);
        slf.proxy_scheme = scheme.to_string();
        Ok(slf)
    }

    /// Enable or disable gzip response decompression (default: enabled).
    fn gzip(mut slf: PyRefMut<'_, Self>, enabled: bool) -> PyRefMut<'_, Self> {
        slf.gzip = Some(enabled);
        slf
    }

    /// Enable or disable TCP_NODELAY (default: enabled).
    fn tcp_nodelay(mut slf: PyRefMut<'_, Self>, enabled: bool) -> PyRefMut<'_, Self> {
        slf.tcp_nodelay = Some(enabled);
        slf
    }

    fn build(&self) -> PyResult<PyDecisionClient> {
        let reqwest_client = self.build_reqwest_client()?;
        let mut builder = SysOneClient::builder().with_reqwest_client(reqwest_client);

        if let Some(kind) = self.adapter_kind {
            builder = builder.with_adapter_kind(kind);
        }
        if let Some(endpoint) = &self.endpoint {
            builder = builder.with_endpoint(endpoint.clone());
        }
        if let Some(model) = &self.model {
            builder = builder.with_model(model.clone());
        }
        if let Some(api_key) = &self.api_key {
            builder = builder.with_api_key(api_key.clone());
        }
        for (name, value) in &self.extra_headers {
            builder = builder.with_header(name.clone(), value.clone());
        }

        let inner = builder.build().map_err(sysone_to_py_err)?;
        Ok(PyDecisionClient { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "DecisionClientBuilder(adapter_kind={:?}, endpoint={:?}, model={:?})",
            self.adapter_kind.map(SysOneAdapterKind::as_str),
            self.endpoint,
            self.model
        )
    }
}

impl PyDecisionClientBuilder {
    fn build_reqwest_client(&self) -> PyResult<reqwest::Client> {
        let mut builder = reqwest::Client::builder();
        let connect_timeout_seconds = if self.timeouts_configured {
            self.connect_timeout_seconds
        } else {
            Some(DEFAULT_CONNECT_TIMEOUT_SECONDS)
        };
        if let Some(secs) = connect_timeout_seconds {
            builder = builder.connect_timeout(parse_duration(secs, "connect_seconds")?);
        }
        if let Some(secs) = self.read_timeout_seconds {
            builder = builder.read_timeout(parse_duration(secs, "read_seconds")?);
        }
        if let Some(secs) = self.total_timeout_seconds {
            builder = builder.timeout(parse_duration(secs, "total_seconds")?);
        }
        if let Some(url) = self.proxy_url.as_deref() {
            let proxy = match self.proxy_scheme.as_str() {
                "http" => reqwest::Proxy::http(url),
                "https" => reqwest::Proxy::https(url),
                _ => reqwest::Proxy::all(url),
            }
            .map_err(|err| PyValueError::new_err(format!("invalid proxy url {url:?}: {err}")))?;
            builder = builder.proxy(proxy);
        } else {
            // Match ClientBuilder's transport contract: ignore ambient proxy
            // env vars unless a proxy was explicitly configured.
            builder = builder.no_proxy();
        }
        if let Some(enabled) = self.gzip {
            builder = builder.gzip(enabled);
        }
        if let Some(enabled) = self.tcp_nodelay {
            builder = builder.tcp_nodelay(enabled);
        }
        builder
            .build()
            .map_err(|err| sysone_to_py_err(sysone::Error::Reqwest(err)))
    }
}

/// Python-facing wrapper around `sysone::Client`.
///
/// Speaks either TypeSafe's System One (`/v1/systemone`, default) or OpenAI's
/// Decisions API (`/v1/decisions`).
#[pyclass(name = "DecisionClient")]
pub(crate) struct PyDecisionClient {
    inner: SysOneClient,
}

#[pymethods]
impl PyDecisionClient {
    /// A client with default Jev / System One settings (`jev-latest`).
    #[new]
    fn new() -> PyResult<Self> {
        PyDecisionClientBuilder::default().build()
    }

    /// Start configuring a decision client.
    #[staticmethod]
    fn builder() -> PyDecisionClientBuilder {
        PyDecisionClientBuilder::default()
    }

    /// Shortcut for a client pointed at a custom endpoint URL.
    #[staticmethod]
    fn from_endpoint(endpoint: EndpointLike) -> PyResult<Self> {
        let builder = PyDecisionClientBuilder {
            endpoint: Some(endpoint.resolve()?.base_url().to_string()),
            ..Default::default()
        };
        builder.build()
    }

    #[getter]
    fn adapter_kind(&self) -> PyDecisionAdapterKind {
        PyDecisionAdapterKind {
            inner: self.inner.adapter_kind(),
        }
    }

    #[getter]
    fn endpoint(&self) -> String {
        self.inner.endpoint().to_string()
    }

    #[getter]
    fn model(&self) -> String {
        self.inner.model().to_string()
    }

    /// Blocking form of [`adecide`](Self::adecide).
    fn decide(&self, py: Python<'_>, request: Bound<'_, PyAny>) -> PyResult<PyDecisionResponse> {
        let req = coerce_decision_request(request)?;
        let response =
            block_on_shared_runtime(py, self.inner.exec(req))?.map_err(sysone_to_py_err)?;
        Ok(PyDecisionResponse { inner: response })
    }

    /// Execute a decision request asynchronously.
    fn adecide<'py>(
        &self,
        py: Python<'py>,
        request: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let req = coerce_decision_request(request)?;
        let client = self.inner.clone();

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let response = client.exec(req).await.map_err(sysone_to_py_err)?;
            Ok(PyDecisionResponse { inner: response })
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "DecisionClient(adapter_kind={:?}, endpoint={:?}, model={:?})",
            self.inner.adapter_kind().as_str(),
            self.inner.endpoint(),
            self.inner.model(),
        )
    }
}

// endregion: --- Client & Builder

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::sysone_error_metadata;
    use reqwest::StatusCode;

    #[test]
    fn parse_decision_adapter_kind_accepts_jev_and_openai() {
        assert_eq!(
            parse_decision_adapter_kind("jev").unwrap(),
            SysOneAdapterKind::Jev
        );
        assert_eq!(
            parse_decision_adapter_kind(" OpenAI ").unwrap(),
            SysOneAdapterKind::OpenAi
        );
        assert!(parse_decision_adapter_kind("anthropic").is_err());
    }

    #[test]
    fn sysone_http_error_metadata_preserves_status_body_and_retryability() {
        let rate_limited = sysone::Error::ResponseError {
            status: StatusCode::TOO_MANY_REQUESTS,
            body: "slow down".to_string(),
        };
        let meta = sysone_error_metadata(&rate_limited);
        assert_eq!(meta.kind, "http_error");
        assert_eq!(meta.status, Some(429));
        assert_eq!(meta.body.as_deref(), Some("slow down"));
        assert!(meta.retryable);

        let bad_req = sysone::Error::ResponseError {
            status: StatusCode::BAD_REQUEST,
            body: "bad input".to_string(),
        };
        let meta = sysone_error_metadata(&bad_req);
        assert_eq!(meta.status, Some(400));
        assert!(!meta.retryable);
    }

    #[test]
    fn sysone_auth_and_config_error_metadata() {
        let auth = sysone_error_metadata(&sysone::Error::AuthNotPresent);
        assert_eq!(auth.kind, "auth_not_present");
        assert!(!auth.retryable);

        let endpoint =
            sysone_error_metadata(&sysone::Error::InvalidEndpoint("not-a-url".to_string()));
        assert_eq!(endpoint.kind, "invalid_endpoint");
        assert!(!endpoint.retryable);
    }

    #[test]
    fn parse_duration_rejects_negative_and_non_finite() {
        assert!(parse_duration(0.0, "timeout").is_ok());
        assert!(parse_duration(1.5, "timeout").is_ok());
        assert!(parse_duration(-1.0, "timeout").is_err());
        assert!(parse_duration(f64::NAN, "timeout").is_err());
        assert!(parse_duration(f64::INFINITY, "timeout").is_err());
    }
}
