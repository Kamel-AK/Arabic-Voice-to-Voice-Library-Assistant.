export default function SideSuggestions({ suggestions, onSelect }) {
  return (
    <aside
      className="side-suggestions"
      aria-label="اقتراحات سريعة"
    >
      <div className="suggestions-heading">
        <span>اقتراحات سريعة</span>
        <strong>ابدأ من هنا</strong>
      </div>

      <div className="suggestion-list">
        {suggestions.map((suggestion) => (
          <button
            key={suggestion.label}
            type="button"
            className="suggestion-chip"
            onClick={() => onSelect(suggestion.prompt)}
          >
            {suggestion.label}
          </button>
        ))}
      </div>
    </aside>
  );
}
