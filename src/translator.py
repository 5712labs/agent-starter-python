import logging
import urllib.parse

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    AutoSubscribe,
    JobContext,
    MetricsCollectedEvent,
    RoomInputOptions,
    RoomOutputOptions,
    StopResponse,
    WorkerOptions,
    cli,
    llm,
    metrics,
    utils,
)
from livekit.plugins import openai, silero, noise_cancellation

load_dotenv(".env.local")

logger = logging.getLogger("translator")

# This example demonstrates how to transcribe audio and translate the text to another language.
# The user transcript is translated and spoken by the agent.

class Translator(Agent):
    def __init__(self):
        super().__init__(
            instructions="not-needed",
            stt = openai.STT(
              model="gpt-4o-transcribe",
              language="ko"
            ),
            # stt=openai.STT(
            #   language="ko",
            #   model="whisper-large-v3",  # 또는 vLLM에서 사용하는 모델명
            #   base_url="https://inference.live.mrxrunway.ai/rest/1662/v1",  # vLLM 서버 주소
            #   api_key="dummy_key",  # vLLM은 보통 API 키가 필요없지만 필수 파라미터라면 더미값
            # ),
            # you can also enable TTS to speak the translation
            # tts=openai.TTS(),
        )
        self._http_session = utils.http_context.http_session()

    async def translate_text(self, text: str, target_lang: str = "en-US") -> str | None:
        """Translate text to target language using Google Translate API"""
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl={target_lang}&dt=t&q={urllib.parse.quote(text)}"
        logger.info(url)

        try:
            async with self._http_session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    return "".join(segment[0] for segment in data[0] if segment[0])
                else:
                    logger.error(f"Translation failed with status: {response.status}")
        except Exception as e:
            logger.error(f"Translation error: {str(e)}")

        return None

    async def on_user_turn_completed(self, chat_ctx: llm.ChatContext, new_message: llm.ChatMessage):
        user_transcript = new_message.text_content
        logger.info(f" -> {user_transcript}")
        # alltranslated = ''
        # translate the user's text
        translated = await self.translate_text(user_transcript)
        if translated:
            # alltranslated += translated + '\n'
            self.session.say(translated)

        # translated = await self.translate_text(text=user_transcript, target_lang='ja-JP')
        # if translated:
        #     # alltranslated += translated + '\n'
        #     self.session.say(translated)

        # translated = await self.translate_text(text=user_transcript, target_lang='zh-CN')
        # if translated:
        #     alltranslated += translated + '\n'
        #     self.session.say(translated)

        translated = await self.translate_text(text=user_transcript, target_lang='vi-VN')
        if translated:
            # alltranslated += translated + '\n'
            self.session.say(translated)

        # if alltranslated:
        #     self.session.say(alltranslated)

        # skip agent LLM response
        raise StopResponse()


async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    session = AgentSession(
        # vad is only needed for non-streaming STT implementations
        # vad=silero.VAD.load(min_silence_duration=0.5),
        vad=silero.VAD.load(),
    )

    @session.on("metrics_collected")
    def on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)

    await session.start(
        agent=Translator(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # LiveKit Cloud enhanced noise cancellation
            # - If self-hosting, omit this parameter
            # - For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
        room_output_options=RoomOutputOptions(
            transcription_enabled=True,
            # audio track is created to emit legacy transcription events for agent
            # you can disable audio output if you are using the text stream
            # https://docs.livekit.io/agents/build/text/
            audio_enabled=True,
            sync_transcription=False,
        ),
    )
    session.output.set_audio_enabled(False)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))