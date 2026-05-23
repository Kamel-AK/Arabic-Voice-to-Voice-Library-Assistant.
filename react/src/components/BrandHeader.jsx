import { motion } from "framer-motion";

export default function BrandHeader() {
  return (
    <motion.header
      className="brand-header"
      initial={{ opacity: 0, y: -12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}
    >
      <span className="brand-mark" aria-hidden="true">
        ◆
      </span>
      <span>روبوت اقتراح الكتب</span>
    </motion.header>
  );
}
