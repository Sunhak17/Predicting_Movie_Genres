interface Props {
  n: number;
  name: string;
}

/** Small "TASK 1 · GENRE" label at the top of a result card. */
export default function Eyebrow({ n, name }: Props) {
  return (
    <p className="eyebrow">
      Task {n} · {name}
    </p>
  );
}
