import { motion } from "framer-motion";

export default function AssistantResponse({ text, userText, isStreaming }) {
  return (
    <motion.div
      className="assistant-response"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.32, ease: "easeOut" }}
    >
      {userText && (
        <div className="assistant-query">
          <span>طلبك</span>
          <strong>{userText}</strong>
        </div>
      )}

      <p className="assistant-answer">{text}</p>

      {isStreaming && (
        <div className="streaming-dots" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
      )}
    </motion.div>
  );
}
