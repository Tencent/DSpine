"""CPU admission tests. The optional integration test uses SGLang's real hook wrapper."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang_dspine.qwen4 import request_guard as guard


class TestQwen4RequestGuard(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)
        self.write_config("Qwen4DSpine2DraftModel")
        self.spec = SimpleNamespace(
            speculative_algorithm="DSPINE2",
            speculative_draft_model_path=str(self.path),
        )
        self.exec = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            kernel=SimpleNamespace(sampling_backend="flashinfer"),
        )
        self.serving = SimpleNamespace(preferred_sampling_params=None)
        self.parallel = SimpleNamespace(tp_size=1)
        self.runtime = SimpleNamespace(
            get_spec=lambda: self.spec,
            get_model=lambda: SimpleNamespace(trust_remote_code=False),
            get_exec=lambda: self.exec,
            get_serving=lambda: self.serving,
            get_parallel=lambda: self.parallel,
        )
        self.enterContext(patch.object(guard, "_runtime", return_value=self.runtime))
        guard._qwen4_draft.cache_clear()
        self.addCleanup(guard._qwen4_draft.cache_clear)

    def write_config(self, architecture):
        (self.path / "config.json").write_text(
            json.dumps({"architectures": [architecture]}), encoding="utf-8"
        )

    def allow(self, params, **flags):
        self.assertIsNone(
            guard.after_generate_contract_error(
                None, {"sampling_params": params, **flags}
            )
        )
        obj = SimpleNamespace(sampling_params=params, **flags)
        self.assertIsNone(guard.after_normalize_generate_request(None, obj))

    def deny(self, params, field, **flags):
        for stream in (False, True):
            body = {"sampling_params": params, "stream": stream, **flags}
            error = guard.after_generate_contract_error(None, body)
            self.assertIn("Qwen4 DSpine2", error)
            self.assertIn(field, error)
            with self.assertRaises(ValueError) as ctx:
                guard.after_normalize_generate_request(None, SimpleNamespace(**body))
            self.assertEqual(error, str(ctx.exception))

    def test_only_our_worker(self):
        for algo in (None, "DFLASH", "EAGLE", "DSPINE20"):
            self.spec.speculative_algorithm = algo
            self.allow({"frequency_penalty": 1.0})
        self.assertEqual(guard._qwen4_draft.cache_info().misses, 0)
        self.write_config("DSpineDraftModel")
        self.spec.speculative_algorithm = "DSPINE"
        self.allow({"repetition_penalty": 1.5})

    def test_dspine2_caches_config_for_both_hooks(self):
        self.deny({"min_new_tokens": 8}, "min_new_tokens")
        self.assertEqual(guard._qwen4_draft.cache_info().misses, 1)

    def test_deepseek_is_not_subject_to_qwen4_validation(self):
        self.write_config("DeepseekV4DSpine2DraftModel")
        for algorithm in ("DSPINE", "DSPINE2"):
            self.spec.speculative_algorithm = algorithm
            self.allow({"min_new_tokens": 8}, return_hidden_states=True)

    def test_cached_alias_decision_respects_revision(self):
        self.spec.speculative_algorithm = "dspine"
        for _ in range(2):
            self.deny({"min_new_tokens": 8}, "min_new_tokens")
        self.assertEqual(guard._qwen4_draft.cache_info().misses, 1)
        self.spec.speculative_draft_model_revision = "different-revision"
        self.write_config("DSpineDraftModel")
        self.allow({"min_new_tokens": 8})
        self.assertEqual(guard._qwen4_draft.cache_info().misses, 2)

    def test_whole_batch_is_validated_before_admission(self):
        for field, value in (
            ("presence_penalty", -0.1),
            ("frequency_penalty", 0.1),
            ("repetition_penalty", 1.2),
            ("min_new_tokens", 2),
            ("sampling_seed", 0),
        ):
            with self.subTest(field=field):
                rows = [{"temperature": 0}, {field: value, "max_new_tokens": 9}]
                self.deny(rows, field)
                self.deny(rows, "batch index 1")

    def test_hidden_states_include_last_and_prompt_only(self):
        for hidden in (True, "last", [False, "last"]):
            self.deny(
                {"max_new_tokens": 0},
                "return_hidden_states",
                return_hidden_states=hidden,
            )
        self.spec.speculative_algorithm = "DFLASH"
        self.allow({}, return_hidden_states="last", return_sampling_mask=True)

    def test_support_mask_and_logprobs_are_different(self):
        sample = {"temperature": 0.6, "top_k": 2, "top_p": 1.0}
        greedy = {"temperature": 0}
        self.allow(sample, return_sampling_mask=True)
        self.allow([greedy, sample], return_sampling_mask=True)
        minp = dict(sample, min_p=0.1)
        self.deny(minp, "return_sampling_mask", return_sampling_mask=True)
        self.deny(minp, "batch index 1", return_sampling_mask=[False, True])
        self.deny([greedy, minp], "batch index 1", return_sampling_mask=True)
        self.allow([greedy, sample], return_sampling_mask=[True, False])
        self.allow({"top_k": 1}, return_sampling_mask=True)
        self.allow({**sample, "max_new_tokens": 1}, return_sampling_mask=True)
        self.allow(
            sample,
            return_logprob=True,
            token_ids_logprob=[1, 2],
            top_logprobs_num=10,
            stream=True,
        )

    def test_limits_and_nulls(self):
        self.allow(None)
        self.allow({"max_new_tokens": 0, "sampling_seed": 0})
        self.allow({"max_new_tokens": 1, "repetition_penalty": 1.1})
        self.allow({"min_new_tokens": 1, "sampling_seed": None})
        self.allow({"temperature": 0, "sampling_seed": 0})
        self.allow({"top_k": 1, "sampling_seed": 123})
        self.allow({"frequency_penalty": None, "repetition_penalty": None})
        self.allow({"top_k": -1, "top_p": 0.8, "min_p": 0.1})
        self.allow({"top_k": 128, "regex": "[0-9]+"})
        self.deny({"max_new_tokens": None, "presence_penalty": 0.2}, "presence_penalty")

    def test_defaults_without_mutation(self):
        self.serving.preferred_sampling_params = {"repetition_penalty": 1.3}
        self.deny(None, "repetition_penalty")
        params = {"repetition_penalty": 1.0}
        self.allow(params)
        self.allow({"repetition_penalty": None})
        self.assertEqual(params, {"repetition_penalty": 1.0})
        self.assertEqual(
            self.serving.preferred_sampling_params, {"repetition_penalty": 1.3}
        )

    def test_deterministic_mode_supplies_seeds_for_stochastic_rows(self):
        self.exec.deterministic.enable_deterministic_inference = True
        self.deny({"temperature": 0.6}, "deterministic")
        self.deny({"sampling_seed": 0}, "sampling_seed")
        self.allow({"max_new_tokens": 1, "sampling_seed": 0})
        self.allow({"temperature": 0.0})
        self.allow({"top_k": 1})
        self.serving.preferred_sampling_params = {"temperature": 0.0}
        self.allow(None)
        self.deny({"temperature": None}, "deterministic")

    def test_low_temperature_scope(self):
        self.allow({"temperature": 1e-6})
        self.allow({"temperature": 1e-5})
        for tp in (2, 4, 8):
            self.parallel.tp_size = tp
            self.allow({"temperature": 1e-6})
        self.allow({"temperature": 0.99e-6})
        self.allow({"temperature": 1.01e-5})
        self.parallel.tp_size = 1
        with patch.dict("os.environ", {"SGLANG_DSPINE2_JOINT_FILTER": "0"}):
            # The retired switch must never re-enable legacy tie truncation.
            self.allow({"temperature": 1e-5})
        self.exec.kernel.sampling_backend = "pytorch"
        self.allow({"temperature": 5e-6})
        self.exec.kernel.sampling_backend = "other"
        self.deny({"temperature": 5e-6}, "temperature")
        self.allow({"temperature": 5e-6, "top_k": 1})

    def test_original_error_precedes_guard(self):
        self.assertEqual(
            guard.after_generate_contract_error(
                "invalid input", {"sampling_params": {"min_new_tokens": 9}}
            ),
            "invalid input",
        )

        def unpublished():
            raise ValueError("not published")

        self.runtime.get_spec = unpublished
        self.allow({"min_new_tokens": 9})

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang not installed")
    def test_sglang_hooks(self):
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn

        contract = _wrap_fn(
            lambda body: None, guard.after_generate_contract_error, HookType.AFTER
        )
        normalize = _wrap_fn(
            lambda self: None, guard.after_normalize_generate_request, HookType.AFTER
        )
        params = [{"temperature": 0}, {"frequency_penalty": 1}]
        self.assertIn("frequency_penalty", contract({"sampling_params": params}))
        with self.assertRaisesRegex(ValueError, "frequency_penalty"):
            normalize(SimpleNamespace(sampling_params=params))

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "SGLang not installed")
    def test_openai_chat_fields_after_adaptation(self):
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn

        normalize = _wrap_fn(
            GenerateReqInput.normalize_batch_and_arguments,
            guard.after_normalize_generate_request,
            HookType.AFTER,
        )

        def adapted(**fields):
            req = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=12,
                temperature=0.6,
                stream=True,
                **fields,
            )
            return GenerateReqInput(
                input_ids=[1, 2],
                sampling_params=req.to_sampling_params(
                    stop=[], model_generation_config={}
                ),
                return_hidden_states=req.return_hidden_states,
                return_sampling_mask=req.return_sampling_mask,
                return_logprob=req.logprobs,
                stream=req.stream,
            )

        normalize(adapted(logprobs=True, top_logprobs=4))
        for fields, message in (
            ({"seed": 0}, "sampling_seed"),
            ({"min_tokens": 2}, "min_new_tokens"),
            ({"presence_penalty": 0.2}, "presence_penalty"),
            ({"return_hidden_states": "last"}, "return_hidden_states"),
            (
                {"return_sampling_mask": True, "return_meta_info": True, "min_p": 0.1},
                "return_sampling_mask",
            ),
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, message),
            ):
                normalize(adapted(**fields))


if __name__ == "__main__":
    unittest.main()
