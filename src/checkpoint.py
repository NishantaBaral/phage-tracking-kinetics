"""Write a complete CSV beside its destination before replacing the prior checkpoint."""


def save_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name("." + path.name + ".part")
    table.to_csv(part, index=False)
    part.replace(path)
