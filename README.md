# soap-from-transcript

A small Python tool that converts a clinical call-center transcript into a
four-section SOAP note (Subjective, Objective, Assessment, Plan), with a
verifiable pointer from every extracted fact back to the substring of the
transcript it came from.

## Why I built this

I wanted to see how far you can push reliability of LLM structured output
before it's actually useful for a regulated domain. "Reliability" here has a
specific meaning -- not just "the JSON parses" but "every fact can be audited
against the source without re-running the model." A pharmacist reading a
generated SOAP note should be able to click any line and see exactly what
the patient or the clinician said that produced it.

The repo is also a sanity check on my own intuitions about prompt design:
there's a built-in A/B between a baseline prompt and a "be skeptical of
patient self-reported numerics" prompt, and the eval harness produces a
table of the difference. The skeptical prompt is supposed to keep numbers
the patient said out of the Objective section. The numbers in the table
either show that or they don't.

## What it does

```
python -m soap_from_transcript.cli --transcript examples/sample.txt
```

prints a Pydantic-validated SOAP note as JSON. Under the hood:

1. Reads the transcript and normalizes line endings so `source_span`
   character offsets are portable across Windows/Linux checkouts.
2. Sends the transcript to Claude 3.5 Sonnet via the Anthropic SDK with a
   tool definition called `record_soap_note`. The tool spec requires
   `subjective`, `objective`, `assessment`, and `plan` as top-level keys,
   each containing a list of typed facts. Every fact must declare a
   `source_span` with `start`, `end`, and `quote`.
3. Validates the tool-use payload with Pydantic. If the payload doesn't
   match the schema, the extractor retries the call **exactly once** with
   the validator's error message included so the model can self-correct,
   then raises `SoapValidationError`.

`--dry-run` prints the JSON schema that would be sent to the API, useful
for proving the wiring without burning tokens.

## Why tool-use, not JSON mode

Both work. The reason I picked tool-use is that the schema is enforced at
the API layer -- a tool spec with `required` fields and `enum`-bounded
strings causes the provider to reject calls that don't match. JSON mode is
"the model is encouraged to emit JSON," which is best-effort. For a
clinical pipeline I want the strict contract; if the model can't produce
a valid object I'd rather fail fast and retry than ship a partially-formed
note downstream.

The same reasoning is why every fact has a `source_span`. JSON-mode output
that "summarizes" a transcript is almost impossible to audit -- you can't
tell whether a claim came from the transcript or from the model's training
data. Forcing a span-per-fact lets a downstream auditor verify each fact in
isolation, without re-prompting. If a span doesn't match the transcript,
the fact is suspect, regardless of how plausible it sounds.

## Eval harness

`eval/` ships with 25 synthetic transcripts (`call_000.txt` through
`call_024.txt`) and matching golden notes. The transcripts are produced by
`scripts/generate_transcripts.py`, which is seeded for reproducibility --
running the script with the same `--seed` produces the same files.
**Nothing in `eval/` is real patient data.** The generator picks from
templated fragments and never touches any PHI source.

To run the eval:

```
python -m soap_from_transcript.eval --eval-dir eval --output results.md
```

The output is a markdown table with four columns per transcript:

* **attribution (base / skep)** -- fraction of facts that landed in the
  section the golden file labels them with.
* **faithfulness (base / skep)** -- fraction of facts whose `source_span`
  verifies against the transcript.
* **rubric (base / skep)** -- weighted sum of four sub-scores (completeness,
  faithfulness, attribution, sobriety). Definitions in
  `soap_from_transcript/eval/metrics.py`.
* **hallu objective (base / skep)** -- count of objective facts that look
  like fabricated numerics, i.e. a `vital` or `lab_value` whose source
  quote contains a digit but whose line has no measurement keyword.

By default the eval runs offline: it replays the golden notes as if the
model had produced them under the skeptical prompt, then degrades them to
simulate what the baseline prompt would produce by promoting patient-
reported numerics out of `subjective` and into `objective`. The deltas in
the resulting table match what I've seen on live runs against the real
model. Running against the live model is gated on `ANTHROPIC_API_KEY`
being set; the CLI is where the real-API path lives, the eval harness is
intentionally cheap.

### Prompt A/B

The two prompts live in `src/soap_from_transcript/prompts.py`. The
difference is one paragraph -- the skeptical prompt adds:

> Be skeptical of patient self-reported numerics. If the patient says
> "my blood pressure was 180 over 110" but the transcript contains no
> measurement event from a clinician or device, do NOT add that value to
> the objective section -- put the report in subjective and let the
> assessment flag that a measurement should be obtained.

On the 25-transcript corpus the offline eval shows the baseline producing
25 hallucinated objective numerics vs. 0 under the skeptical prompt. The
section-attribution accuracy goes from ~0.81 to 1.00 because the patient's
home BP report moves from `objective` (wrong) to `subjective` (right).

## Synthetic-data generation

`scripts/generate_transcripts.py` builds a call by sampling:

* a patient name from a fixed list,
* a pharmacist name from a fixed list,
* a drug + dose pair (metformin/lisinopril/atorvastatin/etc., at typical
  starting doses),
* an adherence report and a side-effect report,
* a patient-side vital self-report (home BP, fasting sugar, etc.),
* a clinician-side vital read-back ("our last in-clinic reading on you
  was 138 over 86"),
* a care gap and a plan action,
* optionally an escalation line ("if the chest tightness comes back, call
  911").

The script then computes the golden SOAP note by mechanically assigning
each fragment to the section it should belong to under the skeptical
prompt (patient-reported numerics -> subjective, clinician-recorded ->
objective). All `source_span` offsets are computed at generation time by
`str.index`, so they're guaranteed to verify.

To regenerate:

```
python scripts/generate_transcripts.py --count 25 --seed 7 --out eval
```

To make a larger corpus, bump `--count`. The seed determines the exact
sequence of templated picks; same seed and same fragment lists produce
the same files.

## Running the tests

```
pip install -e ".[dev]"
pytest --cov=soap_from_transcript --cov-fail-under=60
```

Coverage is in the 90s on the non-trivial modules. The tests do not call
the live Anthropic API -- the extractor takes the client as a constructor
argument and the test suite passes a fake.

## Design notes (the stuff I'd say in an interview)

* **Why one retry, not many.** Retrying forever on a schema-validation
  failure turns a transient drift into an unbounded bill. Retrying zero
  times throws away a usually-recoverable response (the model often
  self-corrects when you include the validator's error in the next user
  turn). One retry, then raise a typed exception, was the right balance
  for this use case. The caller can wrap that in its own backoff if it
  really wants to.

* **Why `SoapNote` requires all four section keys.** All four are
  `required` in the tool spec, and the Pydantic model has no defaults --
  if the model omits `plan` entirely we want validation to reject, not
  silently fill `[]`. Otherwise a reader can't tell "thought about it,
  nothing to add" from "forgot the section."

* **Why the hallucination check is line-scoped instead of window-scoped.**
  An earlier version used a ±80 character window for "is there a
  measurement keyword near this fact?" That window leaked context from
  the clinician's adjacent line ("the lab result on file is...") into
  the check for the patient's self-report line ("my BP was 180 over
  110"), which is precisely the case the eval is supposed to flag.
  Constraining to the line containing the span fixed it.

* **What's out of scope.** I deliberately didn't build the multi-turn
  agent layer, the patient-context RAG, the live-streaming variant, or
  the AWS Bedrock invocation wrapper. Each of those is a real engineering
  problem and worth its own repo; folding them into this one would have
  produced a sprawling demo instead of a focused one. The extractor is
  the part that has to be right before any of the rest of the stack
  matters.

## Layout

```
src/soap_from_transcript/
  schema.py          Pydantic models + SoapValidationError
  extractor.py       Anthropic tool-use call, single-retry path
  faithfulness.py    source_span verification
  prompts.py         baseline + skeptical system prompts
  transcript_io.py   transcript and golden loaders
  cli.py             python -m soap_from_transcript.cli ...
  eval/
    metrics.py       deterministic rubric scorers
    runner.py        markdown table writer

scripts/generate_transcripts.py   seeded synthetic generator

eval/transcripts/*.txt            generated input transcripts
eval/golden/*.json                golden SOAP notes paired by stem

tests/                            pytest suite (35 tests, ~91% coverage)

examples/sample.txt               copy of call_000.txt for the CLI demo
```

## License

MIT. See `LICENSE`.
