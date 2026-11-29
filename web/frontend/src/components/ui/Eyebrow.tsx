interface Props {
  n: number;
  name: string;
}

/** Small telemetry section label at the top of a result card. */
export default function Eyebrow({ n, name }: Props) {
  return (
    <p className="eyebrow" data-task={n}>
      {name}
    </p>
  );
}
