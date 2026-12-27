"""Register the native Fun-ASR-Nano transcription model with ms-swift v4."""
import torch
from swift.model import (Model, ModelGroup, ModelLoader, ModelMeta, MultiModelKeys,
                         register_model, register_model_arch)
from swift.template import Template, TemplateMeta, register_template
from transformers import FunAsrNanoForConditionalGeneration

from nano_data import MODEL_ID, read_audio

NAME = "fun_asr_nano"


class NanoLoader(ModelLoader):
    default_trust_remote_code = False

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = FunAsrNanoForConditionalGeneration
        return super().get_model(model_dir, config, processor, model_kwargs)


class NanoTemplate(Template):
    def _encode(self, inputs):
        if len(inputs.audios) != 1 or len(inputs.messages) != 2:
            raise ValueError("Expected one local recording and one transcription")
        user, answer = inputs.messages
        if user["content"] != "<audio>" or user["role"] != "user" or answer["role"] != "assistant":
            raise ValueError("Use a single <audio> user turn followed by the transcript")
        audio = read_audio(inputs.audios[0])

        # Reuse the exact generation prefix, including the expanded audio tokens.
        features = self.processor.apply_transcription_request(audio, return_tensors="pt")
        prefix = features["input_ids"][0].tolist()
        mask = features["input_features_mask"][0]
        if prefix.count(self.processor.audio_token_id) != int(mask.sum()):
            raise ValueError("Audio placeholders and frames disagree")
        transcript = self.tokenizer.encode(answer["content"].strip(), add_special_tokens=False)
        if not transcript or set(transcript).intersection(self.tokenizer.all_special_ids):
            raise ValueError("Expected plain, non-empty transcript text")
        suffix = transcript + [self.tokenizer.eos_token_id]
        if self.max_length and len(prefix) + len(suffix) > self.max_length:
            raise ValueError(f"Transcription exceeds {self.max_length} tokens. Split the recording and text.")
        return {
            "input_ids": prefix + suffix,
            "labels": [-100] * len(prefix) + suffix,
            "input_features": features["input_features"][0],
            "input_features_mask": mask,
        }

    def _data_collator_mm_data(self, batch):
        return {
            key: torch.nn.utils.rnn.pad_sequence([torch.as_tensor(row[key]) for row in batch], batch_first=True)
            for key in ("input_features", "input_features_mask")
        }


register_model_arch(MultiModelKeys(
    NAME, language_model=["model.language_model", "lm_head"],
    vision_tower="model.audio_tower", aligner="model.multi_modal_projector",
))
register_template(TemplateMeta(
    NAME, prefix=[], prompt=["{{QUERY}}"], chat_sep=None, template_cls=NanoTemplate,
))
register_model(ModelMeta(
    NAME, [ModelGroup([Model(None, MODEL_ID)])], loader=NanoLoader, template=NAME,
    model_arch=NAME, architectures=["FunAsrNanoForConditionalGeneration"],
    is_multimodal=True, task_type="causal_lm", tags=["audio"],
))
