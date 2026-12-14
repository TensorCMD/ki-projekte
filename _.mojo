def main():
    var x = 1
    while (65537 * x) % 21753087012 != 1:
        x += 1
    if x==1:
        print("nicht geschafft")
    else:
        print("d =",x)
