import { titleLabel, type NodeId } from '@tinker/core';
import { useNodeName } from '../state/nodeNames.js';
import { TexText } from '../tex/Tex.js';

/** A node in running HTML text: the lesson's title or symbol, else its id as code. */
export function NodeRef({ id }: { id: NodeId }) {
  const name = useNodeName(id);
  if (!name) return <code>{id}</code>;
  return (
    <span data-testid={`named-${id}`}>
      <TexText>{titleLabel(name) as string}</TexText>
    </span>
  );
}
