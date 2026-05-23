import { motion } from "framer-motion";

const examples = [
  "أريد رواية ملهمة",
  "أريد كتاباً عن تطوير الذات",
  "أريد كتاباً علمياً",
];

export default function PromptExamples({ liveText }) {
  return (
    <motion.div
      className="prompt-examples"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
    >
      <div className="understanding-line">
        <span>ما الذي يفهمه الروبوت؟</span>
        <strong>{liveText}</strong>
      </div>

      <div className="waiting-copy">
        <h2>بانتظار طلبك</h2>
        <div className="example-prompts">
          {examples.map((example) => (
            <span key={example}>{example}</span>
          ))}
        </div>
      </div>
    </motion.div>
  );
}
