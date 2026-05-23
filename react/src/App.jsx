import { useCallback, useMemo, useState } from "react";
import "./App.css";

import AssistantResponse from "./components/AssistantResponse";
import BrandHeader from "./components/BrandHeader";
import HeroSection from "./components/HeroSection";
import PromptExamples from "./components/PromptExamples";
import SideSuggestions from "./components/SideSuggestions";
import useFastApiAssistant from "./hooks/useFastApiAssistant";
import useVoiceAssistant from "./hooks/useVoiceAssistant";

const suggestionItems = [
  { label: "رواية", prompt: "أريد رواية ملهمة" },
  { label: "تطوير الذات", prompt: "أريد كتاباً عن تطوير الذات" },
  { label: "علمي", prompt: "أريد كتاباً علمياً" },
  { label: "تاريخ", prompt: "أريد كتاباً تاريخياً" },
];

const idleMessage = "مرحباً، أخبرني ماذا تحب أن تقرأ";
const listeningMessage = "أنا أستمع إليك الآن، تفضل بالكلام";
const thinkingMessage = "وصلني طلبك، أجهز لك إجابة من المساعد";
const startingMessage = "أجهز محرك المساعد، سيكون جاهزاً بعد قليل";
const readyMessage = "الخادم جاهز، أخبرني ماذا تحب أن تقرأ";
const offlineMessage = "أحاول الاتصال بخادم FastAPI";

function shortenText(text = "", maxLength = 180) {
  if (text.length <= maxLength) return text;
  return `${text.slice(0, maxLength).trim()}...`;
}

export default function App() {
  const [userQuery, setUserQuery] = useState("");
  const [localError, setLocalError] = useState("");

  const {
    assistantText,
    backendMood,
    connectionState,
    error: backendError,
    interrupt,
    isReady,
    isRunning,
    isStarting,
    lastUserText,
    requestPending,
    start,
    submitText,
  } = useFastApiAssistant({ autoStart: true });

  const runRecommendation = useCallback(
    async (query) => {
      const cleanQuery = query.trim();
      if (!cleanQuery) return;

      setLocalError("");
      setUserQuery(cleanQuery);

      try {
        await submitText(cleanQuery);
      } catch (submitError) {
        setLocalError(submitError.message || "تعذر إرسال الطلب إلى الخادم.");
      }
    },
    [submitText]
  );

  const handleFinalResult = useCallback(
    (spokenText) => {
      void runRecommendation(spokenText);
    },
    [runRecommendation]
  );

  const {
    isSupported,
    isListening,
    transcript,
    error: speechError,
    startListening,
    stopListening,
  } = useVoiceAssistant({
    lang: "ar-SA",
    onFinalResult: handleFinalResult,
  });

  const statusText = useMemo(() => {
    if (isListening) return listeningMessage;
    if (assistantText) return shortenText(assistantText);
    if (requestPending) return thinkingMessage;
    if (connectionState === "offline") return offlineMessage;
    if (isStarting) return startingMessage;
    if (isReady) return readyMessage;
    return idleMessage;
  }, [assistantText, connectionState, isListening, isReady, isStarting, requestPending]);

  const robotMood = useMemo(() => {
    if (isListening) return "listening";
    if (backendError || localError) return "error";
    if (requestPending) return "thinking";
    return backendMood || "idle";
  }, [backendError, backendMood, isListening, localError, requestPending]);

  const liveText = useMemo(() => {
    if (isListening && transcript) return transcript;
    if (userQuery) return userQuery;
    if (lastUserText) return lastUserText;
    return "مرحباً";
  }, [isListening, lastUserText, transcript, userQuery]);

  const handleMicClick = () => {
    if (!isSupported) return;

    if (isListening) {
      stopListening();
      return;
    }

    setLocalError("");
    if (!isRunning) {
      start().catch((startError) => {
        setLocalError(startError.message || "تعذر تشغيل الخادم.");
      });
    } else {
      interrupt().catch(() => {});
    }
    startListening();
  };

  const displayError = speechError || localError || backendError;
  const isStreaming =
    Boolean(assistantText) && ["thinking", "speaking"].includes(backendMood || robotMood);

  return (
    <div className="app-shell" dir="rtl">
      <div className="ambient-glow ambient-glow-1" />
      <div className="ambient-glow ambient-glow-2" />
      <div className="ambient-glow ambient-glow-3" />

      <main className="app-container">
        <BrandHeader />

        <SideSuggestions
          suggestions={suggestionItems}
          onSelect={(prompt) => {
            void runRecommendation(prompt);
          }}
        />

        <HeroSection
          robotMood={robotMood}
          statusText={statusText}
          isListening={isListening}
          isSupported={isSupported}
          onMicClick={handleMicClick}
        />

        <section className="conversation-panel" aria-live="polite">
          {!isSupported && (
            <div className="info-box error-box">
              المتصفح الحالي لا يدعم التعرف على الصوت بالشكل المطلوب.
            </div>
          )}

          {connectionState === "offline" && (
            <div className="info-box error-box">شغل خادم FastAPI ثم أعد المحاولة.</div>
          )}

          {displayError && <div className="info-box error-box">{displayError}</div>}

          {assistantText ? (
            <AssistantResponse
              text={assistantText}
              userText={lastUserText || userQuery}
              isStreaming={isStreaming}
            />
          ) : (
            <PromptExamples liveText={liveText} />
          )}
        </section>
      </main>
    </div>
  );
}
