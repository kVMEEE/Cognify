# Computer Networks

## DNS resolution

The Domain Name System (DNS) translates domain names into IP addresses. A recursive DNS resolver obtains an answer on behalf of a client. It may query root, top-level domain and authoritative name servers before returning an answer. Authoritative servers hold the DNS records for a domain.

## Time To Live

Time To Live (TTL) specifies how long a DNS record may remain cached. A DNS record with a TTL of 300 seconds may remain in a resolver cache for five minutes. Caching reduces repeated queries. Shorter TTLs allow updated records to propagate through caches sooner, while longer TTLs reduce query traffic.

## TCP reliability

Transmission Control Protocol (TCP) provides reliable, ordered delivery of a byte stream. TCP uses sequence numbers to order data, acknowledgements to confirm receipt and retransmission to recover lost segments. A TCP connection begins with a three-way handshake using SYN, SYN-ACK and ACK messages.

## UDP transport

User Datagram Protocol (UDP) sends independent datagrams without establishing a connection. UDP does not guarantee delivery, ordering or duplicate protection. Applications can build additional reliability mechanisms when needed. UDP has less transport overhead than TCP and is used for latency-sensitive traffic.

## IP addressing

An IPv4 address contains 32 bits. An IPv6 address contains 128 bits. IP addresses identify network interfaces and support packet routing between networks. A subnet mask separates the network prefix from the host portion of an IPv4 address.

## HTTP communication

Hypertext Transfer Protocol (HTTP) uses a request-response model. A client sends a request containing a method, target and headers. A server returns a response containing a status code, headers and an optional body. HTTPS protects HTTP communication using Transport Layer Security (TLS).
