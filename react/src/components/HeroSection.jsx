import { motion } from "framer-motion";

import ListeningControl from "./ListeningControl";
import PrimaryCTAButton from "./PrimaryCTAButton";
import RobotFace from "./RobotFace";

export default function HeroSection({
  robotMood,
  statusText,
  isListening,
  isSupported,
  onMicClick,
}) {
  return (
    <section className="hero-section">
      <motion.div
        className="hero-copy"
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.55, ease: "easeOut" }}
      >
        <p className="hero-kicker">مساعد ذكي لاختيار قراءتك القادمة</p>
        <h1>
          <span className="hero-title-line">قل لي ماذا تحب</span>
          <span className="hero-title-line"> أن تقرأ</span>
        </h1>
        <p>
          سأقترح عليك كتاباً مناسباً بحسب اهتماماتك.
        </p>
      </motion.div>

      <RobotFace mood={robotMood} statusText={statusText} />

      <div className="hero-actions">
        <PrimaryCTAButton
          isListening={isListening}
          isSupported={isSupported}
          onClick={onMicClick}
        />
        <ListeningControl isListening={isListening} />
      </div>
    </section>
  );
}
