import { motion } from "framer-motion";

const moodConfig = {
  idle: {
    eyeY: 0,
    eyeScaleY: 1,
    eyeGlow: "0 0 24px rgba(164, 220, 255, 0.52)",
    mouthScaleX: 1,
    mouthScaleY: 1,
    mouthRotate: 0,
    mouthRadius: "0 0 999px 999px",
  },
  listening: {
    eyeY: -4,
    eyeScaleY: 0.86,
    eyeGlow: "0 0 34px rgba(126, 240, 200, 0.62)",
    mouthScaleX: 0.58,
    mouthScaleY: 0.28,
    mouthRotate: 0,
    mouthRadius: "999px",
  },
  thinking: {
    eyeY: 1,
    eyeScaleY: 0.9,
    eyeGlow: "0 0 30px rgba(177, 196, 255, 0.54)",
    mouthScaleX: 0.44,
    mouthScaleY: 0.45,
    mouthRotate: 0,
    mouthRadius: "999px",
  },
  loading: {
    eyeY: -1,
    eyeScaleY: 0.74,
    eyeGlow: "0 0 34px rgba(240, 199, 122, 0.54)",
    mouthScaleX: 0.52,
    mouthScaleY: 0.38,
    mouthRotate: 0,
    mouthRadius: "999px",
  },
  speaking: {
    eyeY: -3,
    eyeScaleY: 0.94,
    eyeGlow: "0 0 38px rgba(112, 232, 212, 0.66)",
    mouthScaleX: 0.86,
    mouthScaleY: 0.64,
    mouthRotate: 0,
    mouthRadius: "999px",
  },
  happy: {
    eyeY: -5,
    eyeScaleY: 1,
    eyeGlow: "0 0 36px rgba(126, 240, 200, 0.68)",
    mouthScaleX: 1.22,
    mouthScaleY: 0.72,
    mouthRotate: 0,
    mouthRadius: "0 0 999px 999px",
  },
  sad: {
    eyeY: 3,
    eyeScaleY: 0.82,
    eyeGlow: "0 0 20px rgba(255, 174, 174, 0.42)",
    mouthScaleX: 1.08,
    mouthScaleY: 0.52,
    mouthRotate: 180,
    mouthRadius: "0 0 999px 999px",
  },
  error: {
    eyeY: 2,
    eyeScaleY: 0.7,
    eyeGlow: "0 0 24px rgba(255, 145, 172, 0.54)",
    mouthScaleX: 1.08,
    mouthScaleY: 0.46,
    mouthRotate: 180,
    mouthRadius: "0 0 999px 999px",
  },
};

export default function RobotFace({ mood = "idle", statusText }) {
  const currentMood = moodConfig[mood] || moodConfig.idle;

  return (
    <div className="robot-face-wrapper">
      <motion.div
        className={`robot-stage robot-stage-${mood}`}
        animate={{
          y: [0, -8, 0],
          scale: mood === "happy" ? [1, 1.025, 1] : [1, 1.01, 1],
        }}
        transition={{
          duration: mood === "listening" ? 3 : 4.8,
          repeat: Infinity,
          ease: "easeInOut",
        }}
      >
        <div className="robot-halo" aria-hidden="true" />

        <div className="robot-face" aria-label="وجه الروبوت">
          <div className="robot-ear robot-ear-right" />
          <div className="robot-ear robot-ear-left" />
          <div className="robot-antenna" />
          <div className="robot-screen">
            <div className="robot-eyes-row">
              {[0, 1].map((eye) => (
                <motion.div
                  key={eye}
                  className="robot-eye"
                  animate={{
                    y: currentMood.eyeY,
                    scaleY:
                      mood === "idle"
                        ? [1, 1, 0.12, 1]
                        : currentMood.eyeScaleY,
                    boxShadow: currentMood.eyeGlow,
                  }}
                  transition={{
                    y: { duration: 0.32, ease: "easeOut" },
                    scaleY:
                      mood === "idle"
                        ? {
                            duration: 4.6,
                            times: [0, 0.9, 0.94, 1],
                            repeat: Infinity,
                            delay: eye * 0.04,
                          }
                        : { duration: 0.28 },
                    boxShadow: { duration: 0.3 },
                  }}
                />
              ))}
            </div>

            <motion.div
              className="robot-mouth"
              animate={{
                scaleX: currentMood.mouthScaleX,
                scaleY: currentMood.mouthScaleY,
                rotate: currentMood.mouthRotate,
                borderRadius: currentMood.mouthRadius,
              }}
              transition={{ type: "spring", stiffness: 180, damping: 16 }}
            />
          </div>
        </div>
      </motion.div>

      <motion.p
        className="robot-status-text"
        key={statusText}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.28 }}
      >
        {statusText}
      </motion.p>
    </div>
  );
}
