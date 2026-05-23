import { motion } from "framer-motion";

export default function ListeningControl({ isListening }) {
  return (
    <div className={`listening-control ${isListening ? "is-listening" : ""}`}>
      <motion.span
        className="listening-pulse"
        aria-hidden="true"
        animate={
          isListening
            ? {
                scale: [1, 1.14, 1],
                opacity: [0.72, 1, 0.72],
              }
            : { scale: 1, opacity: 0.72 }
        }
        transition={{
          duration: 1.5,
          repeat: isListening ? Infinity : 0,
          ease: "easeInOut",
        }}
      />
      <span>{isListening ? "يستمع الآن..." : "اضغط لبدء الاستماع"}</span>
    </div>
  );
}
