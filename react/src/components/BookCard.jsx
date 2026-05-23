import { motion, AnimatePresence } from "framer-motion";

export default function BookCard({ book }) {
  return (
    <AnimatePresence mode="wait">
      {book && (
        <motion.div
          key={book.id}
          className="book-card"
          initial={{ opacity: 0, y: 30, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -20, scale: 0.96 }}
          transition={{ duration: 0.45 }}
        >
          <div className="book-badge">{book.category}</div>

          <h2 className="book-title">{book.title}</h2>
          <p className="book-author">تأليف: {book.author}</p>
          <p className="book-description">{book.description}</p>

          <div className="book-tags">
            {book.tags.slice(0, 4).map((tag) => (
              <span key={tag} className="tag">
                {tag}
              </span>
            ))}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}