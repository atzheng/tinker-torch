import type { UsedName } from '../state/nodeNames.js';
import { SvgTex } from '../tex/Tex.js';
import { fitText } from '../state/names.js';

/** A lesson's name in the canvas drawing: the title as SVG text, else the symbol as maths. */
export function SvgName(p: {
  name: UsedName;
  className: string;
  x: number;
  /** Text baseline. */
  y: number;
  width: number;
  middle?: boolean;
  testid?: string;
}) {
  const { title, symbol } = p.name;
  if (title !== undefined || symbol === undefined) {
    return (
      <text
        className={p.className}
        x={p.x}
        y={p.y}
        textAnchor={p.middle ? 'middle' : undefined}
        data-testid={p.testid}
      >
        {fitText(title ?? '', p.width)}
      </text>
    );
  }
  return (
    <SvgTex
      src={symbol}
      box={{ x: p.middle ? p.x - p.width / 2 : p.x, y: p.y - 16, width: p.width, height: 22 }}
      fontSize={14}
      align={p.middle ? 'center' : 'start'}
      className="tk-name-tex"
      testid={p.testid}
    />
  );
}
