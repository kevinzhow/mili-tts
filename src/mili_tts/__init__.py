"""mili-tts: compact on-device speech synthesis package.

The Mandarin Chinese (`zh-l1-1`) module lives at `mili_tts.mili_tts_zh`.
"""
from . import mili_tts_zh
from .mili_tts_zh import Config, MiliTTS, ZhFrontendClient, load, speak

__all__ = [
    "mili_tts_zh",
    "Config",
    "MiliTTS",
    "ZhFrontendClient",
    "load",
    "speak",
]
