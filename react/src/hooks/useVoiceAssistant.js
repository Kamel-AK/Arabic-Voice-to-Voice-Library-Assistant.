import { useEffect, useRef, useState } from "react";

export default function useVoiceAssistant({ lang = "ar-SA", onFinalResult }) {
  const recognitionRef = useRef(null);

  const [isSupported] = useState(
    () => Boolean(window.SpeechRecognition || window.webkitSpeechRecognition)
  );
  const [isListening, setIsListening] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) return undefined;

    const recognition = new SpeechRecognition();
    recognition.lang = lang;
    recognition.continuous = false;
    recognition.interimResults = true;

    recognition.onstart = () => {
      setIsListening(true);
      setError("");
    };

    recognition.onresult = (event) => {
      let fullText = "";

      for (let i = 0; i < event.results.length; i += 1) {
        fullText += `${event.results[i][0].transcript} `;
      }

      const cleaned = fullText.trim();
      setTranscript(cleaned);

      const lastResult = event.results[event.results.length - 1];
      if (lastResult.isFinal && onFinalResult) {
        onFinalResult(cleaned);
      }
    };

    recognition.onerror = (event) => {
      setError(event.error || "حدث خطأ في التعرف على الصوت");
      setIsListening(false);
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognitionRef.current = recognition;

    return () => {
      recognition.stop();
      recognitionRef.current = null;
    };
  }, [lang, onFinalResult]);

  const startListening = () => {
    if (!recognitionRef.current) return;
    setTranscript("");
    setError("");
    recognitionRef.current.start();
  };

  const stopListening = () => {
    if (!recognitionRef.current) return;
    recognitionRef.current.stop();
  };

  return {
    isSupported,
    isListening,
    transcript,
    error,
    startListening,
    stopListening,
  };
}
