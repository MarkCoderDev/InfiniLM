"""Gemma 4 Unified single-request input adapter."""

from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer
        self._static_kv_extent = 0

    def apply_chat_template(self, conversation, **kwargs):
        normalized = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                types = {"image_url": "image", "audio_url": "audio"}
                content = [
                    {"type": types[part["type"]]} if part["type"] in types else part
                    for part in content
                ]
            normalized.append({**message, "content": content})
        kwargs.setdefault("enable_thinking", False)
        return self.processor.apply_chat_template(normalized, **kwargs)

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors="pt",
        **kwargs,
    ):
        if videos:
            raise NotImplementedError("Gemma video inputs are not supported")
        if not images and not audios:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)
        media = {}
        if images:
            media["images"] = images
        if audios:
            media.update(audio=audios, sampling_rate=16000)
        return self.processor(
            text=prompt,
            **media,
            add_special_tokens=False,
            return_tensors=return_tensors,
            **kwargs,
        )

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, audio_ids=None, **kwargs
    ):
        images = self._spans(
            prompt_token_ids, self.processor.image_token_id, image_ids or []
        )
        audio = self._spans(
            prompt_token_ids, self.processor.audio_token_id, audio_ids or []
        )
        return sorted(images + audio, key=lambda span: span["start_index"])

    @staticmethod
    def _spans(prompt_token_ids, token_id, identifiers):
        spans = []
        i = 0
        while i < len(prompt_token_ids):
            if prompt_token_ids[i] != token_id:
                i += 1
                continue
            start = i
            while i < len(prompt_token_ids) and prompt_token_ids[i] == token_id:
                i += 1
            if len(spans) == len(identifiers):
                raise ValueError("Missing media for Gemma placeholder span")
            spans.append(
                dict(
                    start_index=start,
                    end_index=i - 1,
                    identifier=identifiers[len(spans)],
                )
            )
        if len(spans) != len(identifiers):
            raise ValueError("Gemma media and placeholder counts differ")
        return spans

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        from .. import _core

        inputs = super().build_model_inputs(scheduler_output, *args, **kwargs)
        req = scheduler_output.scheduled_requests[0]
        # Transformers 5.20.2 static generation reserves prompt + limit - 1
        # slots, retaining the largest width used on this model. Even masked
        # positions affect BF16 reduction order. Keep logical KV lengths intact.
        limit = req.get_max_tokens()
        if limit is not None and limit > 0:
            self._static_kv_extent = min(
                scheduler_output.cache_row_length,
                max(self._static_kv_extent, len(req.prompt_token_ids) + limit - 1),
            )
            inputs["static_kv_extent"] = self._static_kv_extent
        if not scheduler_output.is_prefill:
            return inputs
        processed = req.processed_inputs
        if not processed or not (
            "pixel_values" in processed or "input_features" in processed
        ):
            return inputs
        if scheduler_output.prefix_hit_len:
            raise ValueError("Disable prefix caching for Gemma media requests")
        if "input_features" in processed:
            clips = processed["input_features"]
            masks = processed["input_features_mask"]
            spans = self._spans(
                req.prompt_token_ids, self.processor.audio_token_id, range(len(clips))
            )
            if len(clips) != len(masks):
                raise ValueError("Gemma audio mask count mismatch")
            features, ranges = [], []
            for frames, mask, span in zip(clips, masks, spans):
                start, end = span["start_index"], span["end_index"] + 1
                valid = frames[mask.bool()]
                if valid.ndim != 2 or valid.shape[0] != end - start:
                    raise ValueError(
                        "Gemma waveform frame and placeholder counts differ"
                    )
                features.append(_core.from_torch(valid.contiguous()))
                ranges.extend([start, end])
            inputs.update(audio_features=features, audio_token_ranges=ranges)
        if "pixel_values" not in processed:
            return inputs
        pixels = processed["pixel_values"]
        coords = processed["image_position_ids"]
        spans = self._spans(
            req.prompt_token_ids, self.processor.image_token_id, range(len(pixels))
        )
        if len(coords) != len(pixels):
            raise ValueError("Gemma image coordinate count mismatch")
        import torch

        grids, patches, ranges = [], [], []
        for values, xy, span in zip(pixels, coords, spans):
            start, end = span["start_index"], span["end_index"] + 1
            valid = xy[(xy >= 0).all(-1)].long()
            if len(valid) != end - start or not torch.equal(
                valid, xy[: len(valid)].long()
            ):
                raise ValueError("Invalid Gemma patch padding or token count")
            width, height = (valid.max(0).values + 1).tolist()
            order = torch.arange(len(valid))
            if width * height != len(valid) or not torch.equal(
                valid, torch.stack([order % width, order // width], dim=1)
            ):
                raise ValueError("Expected row-major Gemma image positions")
            grids.append(_core.from_list([1, height, width], dtype=_core.int64))
            patches.append(_core.from_torch(values.contiguous()))
            ranges.extend([start, end])
        inputs.update(
            pixel_values=patches, image_grid_thw=grids, visual_token_ranges=ranges
        )
        return inputs
