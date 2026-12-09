import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/** Renders an answer's markdown (lists, bold, tables) with the chat's typography. */
export function Markdown({ children }: { children: string }) {
  return (
    <div className="answer">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => (
            <a href={href} target="_blank" rel="noreferrer">
              {children}
            </a>
          ),
          table: ({ children }) => (
            <div className="overflow-x-auto">
              <table>{children}</table>
            </div>
          ),
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
