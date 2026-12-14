def main() raises:
    var malicious: List[String] = [
        "19", "23", "137", "138", "139",
        "389", "445", "1080", "1433", "1434",
        "2745", "3127", "3389", "4444",
        "4899", "5000", "5554", "6129",
        "6665", "6666", "6667", "6668",
        "6669", "8866", "9898", "9988",
        "12345", "27374", "31337"
    ]

    var nmapout: String = input("Enter nmap output: ")

    var found: List[String] = []

    for line in nmapout.split("\n"):
        var parts = line.split("/")

        if len(parts) > 1:
            var port = String(parts[0].strip())

            for badport in malicious:
                if port == badport:
                    found.append(port)
                    print("Suspicious port found: " + port)

    if len(found) == 0:
        print("No matching ports found.")