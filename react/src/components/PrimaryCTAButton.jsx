import { motion } from "framer-motion";

export default function PrimaryCTAButton({ isListening, isSupported, onClick }) {
  return (
    <motion.button
      type="button"
      className="primary-cta"
      onClick={onClick}
      disabled={!isSupported}
      whileHover={isSupported ? { y: -2 } : undefined}
      whileTap={isSupported ? { scale: 0.98 } : undefined}
    >
      <span className="cta-icon" aria-hidden="true">
        {isListening ? "■" : "●"}
      </span>
      <span>{isListening ? "إيقاف الاستماع" : "ابدأ التحدث"}</span>
    </motion.button>
  );
}
