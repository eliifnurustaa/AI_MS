"""TRIBE v2 (Transformer for In-silico Brain Experiments) architecture simulation.

TRIBE v2 is Meta FAIR's brain encoding model that predicts fMRI responses
across video, audio, and text stimuli using three pre-trained encoders:
- Text: LLaMA 3.2-3B (1024-token context, 2 Hz)
- Video: V-JEPA2-Giant (64 frames, 4-sec window)
- Audio: Wav2Vec-BERT 2.0

These are fused through an 8-layer, 8-head Transformer with 100-sec
temporal aggregation, predicting activity at ~70,000 brain points.
"""

from dataclasses import dataclass, field

import numpy as np

from ai_ms.config import TRIBE_V2_CONFIG, BRAIN_NETWORKS


@dataclass
class BrainResponse:
    """Predicted brain response from TRIBE v2 simulation."""
    stimulus_type: str  # "text", "video", "audio", "multimodal"
    cortical_activation: np.ndarray   # (n_cortical_vertices,)
    subcortical_activation: np.ndarray  # (n_subcortical_voxels,)
    network_activations: dict[str, float]  # per-network mean activation
    temporal_resolution_hz: float
    subject_id: str


class TRIBEv2Simulator:
    """Simplified TRIBE v2 brain encoding model.

    Simulates the multi-modal architecture that processes text, video,
    and audio stimuli to predict whole-brain fMRI activation patterns.
    """

    def __init__(self, seed: int = 42):
        self.config = TRIBE_V2_CONFIG
        self.rng = np.random.default_rng(seed)
        self.n_cortical = self.config["cortical_vertices"]
        self.n_subcortical = self.config["subcortical_voxels"]

        # Initialize brain network spatial templates
        self._network_templates = self._create_network_templates()

    def _create_network_templates(self) -> dict[str, np.ndarray]:
        """Create spatial templates for major brain networks.

        Each network occupies a different region of the cortical surface.
        """
        templates = {}
        n = self.n_cortical
        vertices_per_network = n // len(BRAIN_NETWORKS)

        for i, network in enumerate(BRAIN_NETWORKS):
            template = np.zeros(n)
            start = i * vertices_per_network
            end = min(start + vertices_per_network, n)
            template[start:end] = self.rng.uniform(0.3, 1.0, end - start)
            # Add some spread to neighboring regions
            spread = vertices_per_network // 4
            if start > spread:
                template[start - spread:start] = self.rng.uniform(0, 0.3, spread)
            if end + spread < n:
                template[end:end + spread] = self.rng.uniform(0, 0.3, spread)
            templates[network] = template

        return templates

    def encode_text(self, text: str) -> np.ndarray:
        """Simulate text encoding via LLaMA 3.2-3B.

        Primarily activates language network (Broca/Wernicke areas)
        and default mode network.
        """
        # Text complexity as proxy for neural engagement
        complexity = min(len(text.split()) / 100, 1.0)

        activation = np.zeros(self.n_cortical)
        activation += self._network_templates["Language Network (Broca/Wernicke)"] * complexity * 0.8
        activation += self._network_templates["Default Mode Network (DMN)"] * complexity * 0.4
        activation += self.rng.normal(0, 0.05, self.n_cortical)
        return np.clip(activation, 0, 1)

    def encode_video(self, n_frames: int = 64) -> np.ndarray:
        """Simulate video encoding via V-JEPA2-Giant.

        Primarily activates visual and motor networks.
        """
        motion_factor = min(n_frames / 64, 1.0)

        activation = np.zeros(self.n_cortical)
        activation += self._network_templates["Visual Network"] * motion_factor * 0.9
        activation += self._network_templates["Motor Network"] * motion_factor * 0.3
        activation += self.rng.normal(0, 0.05, self.n_cortical)
        return np.clip(activation, 0, 1)

    def encode_audio(self, duration_sec: float = 4.0) -> np.ndarray:
        """Simulate audio encoding via Wav2Vec-BERT 2.0.

        Primarily activates auditory and language networks.
        """
        duration_factor = min(duration_sec / 4.0, 1.0)

        activation = np.zeros(self.n_cortical)
        activation += self._network_templates["Auditory Network"] * duration_factor * 0.85
        activation += self._network_templates["Language Network (Broca/Wernicke)"] * duration_factor * 0.4
        activation += self.rng.normal(0, 0.05, self.n_cortical)
        return np.clip(activation, 0, 1)

    def predict_brain_response(self, stimulus_type: str = "multimodal",
                               text: str = "The patient watched a film.",
                               n_video_frames: int = 64,
                               audio_duration: float = 4.0,
                               subject_id: str = "sub-001") -> BrainResponse:
        """Predict whole-brain fMRI response to multimodal stimuli.

        Fuses text, video, and audio encodings through the shared
        Transformer (8 layers, 8 heads) with 100-sec temporal window.
        """
        # Encode each modality
        text_act = self.encode_text(text) if stimulus_type in ("text", "multimodal") else np.zeros(self.n_cortical)
        video_act = self.encode_video(n_video_frames) if stimulus_type in ("video", "multimodal") else np.zeros(self.n_cortical)
        audio_act = self.encode_audio(audio_duration) if stimulus_type in ("audio", "multimodal") else np.zeros(self.n_cortical)

        # Temporal aggregation (simulated fusion)
        cortical = np.clip(text_act * 0.33 + video_act * 0.34 + audio_act * 0.33, 0, 1)

        # Add subject-specific variation (TRIBE v2's subject-specific prediction)
        subject_noise = self.rng.normal(0, 0.03, self.n_cortical)
        cortical = np.clip(cortical + subject_noise, 0, 1)

        # Subcortical activation (simulated)
        subcortical = self.rng.uniform(0.1, 0.5, self.n_subcortical)

        # Per-network mean activations
        network_acts = {}
        for name, template in self._network_templates.items():
            mask = template > 0.1
            if mask.any():
                network_acts[name] = round(float(np.mean(cortical[mask])), 4)
            else:
                network_acts[name] = 0.0

        return BrainResponse(
            stimulus_type=stimulus_type,
            cortical_activation=cortical,
            subcortical_activation=subcortical,
            network_activations=network_acts,
            temporal_resolution_hz=self.config["fmri_sampling_hz"],
            subject_id=subject_id,
        )

    def zero_shot_prediction(self, subject_id: str = "new-subject",
                             stimulus_type: str = "text",
                             text: str = "A new sentence.") -> BrainResponse:
        """Zero-shot prediction for an unseen subject.

        TRIBE v2's key capability: predicting brain responses for subjects
        not in the training set (720+ individuals), new languages, and
        novel tasks.
        """
        return self.predict_brain_response(
            stimulus_type=stimulus_type,
            text=text,
            subject_id=f"zero-shot-{subject_id}",
        )
