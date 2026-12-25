# Evaluation

I compare models and weights with two exams and one speed test. Python 3 and the standard library are enough to ask the questions. Grading also needs docker.

## What the exams cover

| | Exam 1 | Exam 2 |
| --- | ---: | ---: |
| Graded tasks, each in Italian and English | 24 | 60 |
| Graded questions | 48 | 120 |
| Shell commands (tasks) | 8 | 28 |
| Tool calls (tasks) | 6 | 8 |
| Text work (tasks) | 6 | 8 |
| Short reasoning and facts (tasks) | 4 | 16 |
| Open texts without a verdict | 8 | 0 |

Exam 1 is in [exam1.py](exam1.py), exam 2 in [exam2.py](exam2.py). Exam 2 was written separately from exam 1. Neither exam is part of the calibration text. One calibration prompt is close to an exam 1 question: a train journey, with other times. Names and events in the questions are invented.

## Run

Build the shell used for grading once. The build downloads Ubuntu packages.

```sh
docker build -t rk3588-npu-eval evaluation
python3 evaluation/quality.py selftest
python3 evaluation/quality.py run --base-url http://127.0.0.1:8080 --out answers.json
python3 evaluation/quality.py grade answers.json
```

`run` works with an OpenAI compatible chat endpoint. It asks each question once, with temperature 0, seed 1, at most 900 output tokens, no prompt cache and thinking disabled. It saves after every answer. If you run it again with the same file, it asks only what is missing. A request that the server rejects is saved as a failed answer. If the server is busy or unreachable, the run stops and saves nothing for that question.

Useful options:

- `--exam 1` or `--exam 2` selects one exam. The default is both.
- `--only hidden.it swap` selects single questions, or a task in both languages.
- `--model NAME` sets the model. The default is the first entry of `/v1/models`.
- `--extra` merges a JSON object into each request. A `null` value removes a field. `rocket_batch_tail` belongs to my engine. llama.cpp needs `--extra '{"chat_template_kwargs":{"enable_thinking":false}}'` to turn thinking off.

`OPENAI_API_KEY` is sent if it is set.

`grade` takes one or more answer files. The file name labels the run. It prints one summary for each exam and writes `grades.json` next to the first file, or to `--out`.

## How verdicts are decided

Shell answers are executed, not read. The grader takes the command from the answer, runs it on a small set of files and checks the result. This happens in a new container with no network and no mounts, with limits on memory, processes and time. I never run an answer on the host. Treat answers as untrusted code all the same.

Tool calls are checked by the function name and arguments. Where a tool result is scripted, the final reply is checked too. Text and reasoning answers are checked by fixed rules: required values, format, length and language. An answer cut at the token limit fails wherever the rule reads the text.

`selftest` runs every grader on reference answers that must pass or fail. It has 48 cases for exam 1 and 410 for exam 2.

## Speed

```sh
python3 evaluation/speed.py --base-url http://127.0.0.1:8080 --out speed.json
```

It first sends a fixed prompt of 512 token IDs three times and asks for 129 output tokens. It says whether the answer is the text that Qwen3.5 4B W4A8 gives on the NPU, the same for the published and the recalibrated weights. Other models answer differently. A server that does not take token IDs is reported as skipped. `--no-prompt512` leaves this part out.

Then it sends the six chat requests in [requests.json](requests.json), with seed 42 and at most 128 output tokens.

[prompt512.json](prompt512.json) holds the first 512 tokens of the WikiText-2 test set in the Qwen3.5 tokenizer. The text comes from Wikipedia contributors and is available under the Creative Commons Attribution-ShareAlike license.

All requests are streamed. Times are taken on the client from the moment the request is sent:

- first text: the first event with text or reasoning;
- total: the end of the stream;
- ms per token: the time from the first to the last text event, divided by output tokens minus one.

The token count comes from `stream_options.include_usage`. Without it, ms per token is left empty. An existing output file is never overwritten.

## Reproduce the published comparison

The [published comparison](../results/quality-it-en.md) uses exam 1 and 41 short questions from exam 2. Start the service with one weight set, then run:

```sh
python3 evaluation/quality.py run --base-url http://127.0.0.1:8080 --out published.json --exam 1
python3 evaluation/quality.py run --base-url http://127.0.0.1:8080 --out published.json --only \
  contact.en contact.it end.en fx.en fx.it hidden.en json-staff.en leave.it light.en light.it \
  mdlines.it noaddress.en nocall.en nocall.it noorigin.en avoid.en avoid.it books.en books.it \
  bullets.en bullets.it deldebug.en deldebug.it gzip.en gzip.it header.en joincomma.it \
  json-order.en json-order.it json-staff.it mdlines.en rmtmp.en rmtmp.it swap.en swap.it \
  telegram.en telegram.it trailing.en trailing.it versions.en versions.it
```

Restart the service with the other weight set and repeat with `--out recalibrated.json`. Then:

```sh
python3 evaluation/quality.py grade published.json recalibrated.json
```

On the answers I saved, this code gives the same automatic verdict as my first grading for all 178. New runs can differ if the engine, the weights or the tools in the container change.

The published table is not only automatic. I read all answers again without knowing which weights wrote them and corrected 7 of 178 verdicts. [The result file](../results/quality-it-en.json) lists them under `automatic`. `grade` does not apply these corrections.

## Known limits

- One answer for each question. Greedy decoding does not remove all variation between engines.
- The graders are automatic and strict about format. They can reject a correct answer or accept a weak one.
- The sets are small. A difference of a few questions means little.
- The open texts of exam 1 have no verdict.
- The languages are Italian and English only.
- The container uses the current Ubuntu 24.04 packages. A different version of a tool can change a shell verdict.

## Tests

```sh
python3 evaluation/test_quality.py
python3 evaluation/test_speed.py
```

They use a fake server on 127.0.0.1. Without docker, the shell cases are skipped.
