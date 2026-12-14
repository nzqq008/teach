import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

/** Normalize \(...\) and \[...\] to $...$ and $$...$$ outside fenced code blocks. */
function normalizeMathDelimiters(raw: string): string {
  const parts = raw.split(/(```[\s\S]*?```)/g);
  return parts
    .map((seg, i) => {
      if (i % 2 === 1) return seg;
      return seg
        .replace(/\\\[([\s\S]*?)\\\]/g, (_, expr) => `\n$$\n${expr.trim()}\n$$\n`)
        .replace(/\\\(([\s\S]*?)\\\)/g, (_, expr) => `$${expr.trim()}$`);
    })
    .join('');
}

function evalMathExpr(expr: string, x: number): number | null {
  try {
    const safe = expr
      .replace(/\^/g, '**')
      .replace(/\b(sin|cos|tan|abs|sqrt|exp|log|pow|floor|ceil)\b/g, 'Math.$1')
      .replace(/\bln\b/g, 'Math.log')
      .replace(/\bpi\b/gi, 'Math.PI')
      .replace(/\be\b/g, 'Math.E');
    if (/[^0-9xX+\-*/().,\sA-Za-z_]/.test(safe)) return null;
    const fn = new Function('x', `return (${safe});`);
    const y = Number(fn(x));
    return Number.isFinite(y) && Math.abs(y) < 1e4 ? Number(y.toFixed(4)) : null;
  } catch {
    return null;
  }
}

interface PlotSpec {
  title?: string;
  xMin?: number;
  xMax?: number;
  yMin?: number;
  yMax?: number;
  functions: { label: string; expr: string; color?: string }[];
}

const COLORS = ['#4f46e5', '#059669', '#e11d48', '#d97706'];

function FunctionPlot({ code }: { code: string }) {
  let spec: PlotSpec | null = null;
  try {
    const parsed = JSON.parse(code);
    if (parsed && Array.isArray(parsed.functions) && parsed.functions.length > 0) {
      spec = parsed;
    }
  } catch {
    return null;
  }
  if (!spec) return null;

  const xMin = spec.xMin ?? -4;
  const xMax = spec.xMax ?? 4;
  const steps = 80;
  const dx = (xMax - xMin) / steps;
  const data = Array.from({ length: steps + 1 }, (_, idx) => {
    const x = Number((xMin + idx * dx).toFixed(3));
    const row: Record<string, number | null> = { x };
    spec!.functions.forEach((f, fi) => {
      const y = evalMathExpr(f.expr, x);
      if (y !== null && spec!.yMin !== undefined && y < spec!.yMin) row[`f${fi}`] = null;
      else if (y !== null && spec!.yMax !== undefined && y > spec!.yMax) row[`f${fi}`] = null;
      else row[`f${fi}`] = y;
    });
    return row;
  });

  return (
    <div className="my-3 bg-white border border-indigo-100 rounded-xl p-3 shadow-xs">
      {spec.title && <div className="text-xs font-semibold text-indigo-800 mb-2">{spec.title}</div>}
      <div className="h-52 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 6, right: 14, left: -12, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="x" type="number" domain={[xMin, xMax]} tick={{ fontSize: 10 }} />
            <YAxis
              type="number"
              domain={[spec.yMin ?? 'auto', spec.yMax ?? 'auto']}
              tick={{ fontSize: 10 }}
            />
            <ReferenceLine x={0} stroke="#94a3b8" strokeWidth={1.2} />
            <ReferenceLine y={0} stroke="#94a3b8" strokeWidth={1.2} />
            <Tooltip formatter={(val: any) => (typeof val === 'number' ? val.toFixed(3) : val)} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            {spec.functions.map((f, fi) => (
              <Line
                key={fi}
                type="monotone"
                dataKey={`f${fi}`}
                name={f.label}
                stroke={f.color || COLORS[fi % COLORS.length]}
                strokeWidth={2}
                dot={false}
                connectNulls={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function MarkdownView({
  content,
  inverted = false,
  inline = false,
}: {
  content: string;
  inverted?: boolean;
  inline?: boolean;
}) {
  const normalized = normalizeMathDelimiters(content);
  const cls = `${inverted ? 'prose-apex-inverted' : 'prose-apex'} ${inline ? 'prose-inline' : 'text-sm'}`;
  return (
    <div className={cls}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
        components={{
          code({ className, children, ...props }) {
            if (className === 'language-plot') {
              const raw = String(children).trim();
              const plot = FunctionPlot({ code: raw });
              if (plot) return plot;
            }
            return (
              <code className={className} {...props}>
                {children}
              </code>
            );
          },
        }}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
}
