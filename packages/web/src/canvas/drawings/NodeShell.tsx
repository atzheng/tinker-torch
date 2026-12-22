import { createContext, useContext, type ReactNode } from 'react';
import { ownsParams, parsePort, type Graph, type Node } from '@tinker/core';
import { fitName, legibleAt } from '../pure.js';
import { SvgTex } from '../../tex/Tex.js';
import { splitTex } from '../../tex/Tex.js';
import { useNodeName } from '../../state/nodeNames.js';

/**
 * The one node component (CONTRACTS.md section 10, "Visual language"). Every piece in layer view,
 * and every box in neuron view, is drawn by this shell; pieces only choose what goes in the slots.
 * No piece draws its own outline, port or state colour.
 */

/** Ordinary pieces share one style; the three roles below are the only special ones. */
export type NodeRole = 'input' | 'pred' | 'loss' | 'param';

/** The pins of a graph (`Graph` has them); only these fields are read. */
export type RolePins = { predictions: readonly string[]; loss: string | null };

const pinTarget = (ref: string): string => parsePort(ref).node;

/**
 * The role of a node, or undefined for an ordinary one. The single place that maps graph data to
 * roles: the data pieces (Input, Target) are the input role, the node carrying the L pin is the
 * loss role, and a piece that owns parameters (Linear, Weight, Bias, Lookup) is the param role.
 * The 'pred' role belongs to the yhat pin only: no node gets it.
 */
export function roleOfNode(node: Node, pins?: RolePins): NodeRole | undefined {
  if (node.type === 'input' || node.type === 'target') return 'input';
  if (pins && pins.loss !== null && pinTarget(pins.loss) === node.id) return 'loss';
  // A piece that owns parameters is drawn in the parameter colour. The piece that computes a yhat is
  // not coloured as the prediction: that role belongs to the yhat pin only (tinker-92a).
  if (ownsParams(node)) return 'param';
  return undefined;
}

/** What a node is: a value (data or a free parameter, a pill) or an operation (a rounded rectangle). */
export type NodeShape = 'value' | 'op';

/**
 * The single place that maps graph data to a node's shape (tinker-paq). Values: Input, Target,
 * Column, an unwired Bias (a free parameter: its optional `in` port has no wire) and a Weights tap
 * (it reads a Linear's W). Everything else, including a Bias with an input, is an operation.
 */
export function shapeOfNode(node: Node, graph: Pick<Graph, 'edges'>): NodeShape {
  switch (node.type) {
    case 'input':
    case 'target':
    case 'column':
    case 'weights':
      return 'value';
    case 'bias':
      return graph.edges.some((e) => parsePort(e[1]).node === node.id) ? 'op' : 'value';
    default:
      return 'op';
  }
}

/** The shape the enclosing node group has; the shell reads it so no piece passes it down. */
export const NodeShapeContext = createContext<NodeShape>('op');

/** The id of the enclosing node, so the shell can show the lesson's name for it. */
export const NodeIdContext = createContext<string | undefined>(undefined);

/** Pieces whose glyph is a data symbol (x, y), which a lesson's symbol replaces. */
const DATA_PIECES = new Set(['input', 'column', 'target']);

/** The glyph (TeX, no dollars) of a role badge. */
export const ROLE_GLYPH: Record<Exclude<NodeRole, 'param'>, string> = {
  input: 'x',
  pred: '\\hat{y}',
  loss: 'L',
};

/** Box (node-local units) a custom glyph `slot` must stay inside: the KaTeX bead's foreignObject goes here. */
export function slotBox(w: number, h: number) {
  return { x: w - 52, y: h / 2 - 10, width: 40, height: 32 };
}

/** Corner radius of the body; the state ring sits 4 units outside it. */
export const NODE_RADIUS = 8;
/** Corner radius of a body: fully rounded ends (a pill) for a value. */
export const bodyRadius = (shape: NodeShape, h: number): number =>
  shape === 'value' ? h / 2 : NODE_RADIUS;
export const PORT_R = 4.5;
const PAD = 12;
const NAME_PX = 15;
const SECONDARY_PX = 13;

export type NodeShellProps = {
  w: number;
  h: number;
  /** Piece type, for `data-piece`. */
  piece: string;
  /** The piece's name, top left. Always drawn. */
  name: string;
  /** TeX (no dollar signs) for the operation or role badge, right slot. Ignored when `slot` is given. */
  glyph?: string;
  /** A role badge (x, y-hat, L) instead of plain glyph text. Needs `role`. */
  badge?: boolean;
  /** TeX qualifier, top right (Feature options, a weight penalty). Drawn when legible. */
  tag?: string;
  /** Custom content for the right slot (the Linear heat map), drawn in place of the glyph. */
  slot?: ReactNode;
  /** Secondary info, bottom left, one entry per line (at most two). Both are always drawn. A line with `$...$` is typeset as maths. */
  secondary?: string[];
  /** `data-testid` of the second secondary line, when a test or a caller needs to find it. */
  secondaryTestId?: string;
  role?: NodeRole;
  /** Input ports on the left edge (spread evenly, as `inputPortAt`) and an output port on the right. */
  inPorts: number;
  outPort: boolean;
  scale?: number;
  children?: ReactNode;
};

export function NodeShell(p: NodeShellProps) {
  const { w, h } = p;
  const shape = useContext(NodeShapeContext);
  const lines = p.secondary ?? [];
  const small = legibleAt(p.scale, SECONDARY_PX);
  // A lesson's title or symbol takes the place of the piece name; a symbol also replaces the
  // default data symbol (in the glyph slot when the title has the name row).
  const id = useContext(NodeIdContext);
  const named = useNodeName(id);
  const symbolName = named?.title === undefined ? named?.symbol : undefined;
  const name = fitName(p.scale, named?.title ?? p.name, w - PAD - 6, NAME_PX);
  let { glyph, badge } = p;
  if (named?.symbol !== undefined) {
    badge = false;
    glyph = DATA_PIECES.has(p.piece) && named.title !== undefined ? named.symbol : undefined;
  } else if (named && (p.piece === 'bias' || p.piece === 'scalew')) glyph = undefined;
  const secondaryY = lines.length > 1 ? [h - 24, h - 10] : [h - 12];
  return (
    <g data-piece={p.piece} data-role={p.role} data-shape={shape}>
      <rect className="tk-body" x={0} y={0} width={w} height={h} rx={bodyRadius(shape, h)} />
      {symbolName === undefined ? (
        <text className="tk-name" x={PAD} y={NAME_PX + 4} style={{ fontSize: name.size }}>
          {name.text}
        </text>
      ) : (
        <SvgTex
          src={symbolName}
          box={{ x: PAD, y: 2, width: w - PAD - 6, height: 24 }}
          fontSize={name.size}
          align="start"
          className="tk-name-tex"
          testid={`name-${id}`}
        />
      )}
      {p.tag && small && (
        <SvgTex
          src={p.tag}
          box={{ x: w / 2, y: 3, width: w / 2 - PAD, height: 22 }}
          fontSize={11}
          align="end"
          className="tk-secondary-tex"
        />
      )}
      {lines.map((t, i) =>
        splitTex(t).some((x) => x.tex) ? (
          <SvgTex
            key={i}
            src={t}
            mixed
            box={{ x: PAD, y: (secondaryY[i] ?? 0) - 12, width: w - 2 * PAD, height: 16 }}
            fontSize={SECONDARY_PX}
            align="start"
            className="tk-secondary-tex"
            testid={i === 1 ? p.secondaryTestId : undefined}
          />
        ) : (
          <text
            key={i}
            className="tk-secondary"
            data-testid={i === 1 ? p.secondaryTestId : undefined}
            x={PAD}
            y={secondaryY[i]}
            fontSize={SECONDARY_PX}
          >
            {t}
          </text>
        ),
      )}
      <g className="tk-slot">
        {p.slot ??
          (badge ? (
            <g className="tk-badge" transform={`translate(${w - PAD - 10} ${h / 2 + 4})`}>
              <circle r={10} />
              <SvgTex
                src={glyph ?? ''}
                box={{ x: -10, y: -10, width: 20, height: 20 }}
                fontSize={13}
                align="center"
                className="tk-badge-tex"
              />
            </g>
          ) : (
            glyph !== undefined && (
              <SvgTex
                src={glyph}
                box={slotBox(w, h)}
                fontSize={Math.min(name.size, glyph.length > 4 ? 13 : 15)}
                align="end"
              />
            )
          ))}
      </g>
      {p.children}
      {Array.from({ length: p.inPorts }, (_, k) => (
        <circle
          key={k}
          className="tk-port-static"
          cx={0}
          cy={(h * (k + 1)) / (p.inPorts + 1)}
          r={PORT_R}
        />
      ))}
      {p.outPort && <circle className="tk-port-static" cx={w} cy={h / 2} r={PORT_R} />}
    </g>
  );
}
