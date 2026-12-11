// The face swap's one-click model fetch (src/ui/FaceSwapModelAssets.cpp)
// against the real publisher: every file lands in the given folder with its
// pinned size and SHA-256; a file cut short is found by the size check the
// editor uses and fetched again (the others stay untouched); with the primary
// source refused the publisher's mirror delivers the same file. Network and
// about 900 MB of downloads: run by hand, never from CTest.
//   veyra_face_swap_fetch_tests <empty-or-previous-folder>
#include "../../src/ui/FaceSwapModelAssets.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTest>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace veyra::ui;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    std::fflush(stdout);
    if (!ok) ++failures;
}

// One download run; prints the hosts the status names and the progress every 100 MB.
bool fetch(const QString& root, std::span<const ModelAsset> assets, QString& finalStatus, std::chrono::seconds limit,
           QStringList* seen = nullptr) {
    ModelAssets loader(root, assets);
    QStringList statuses;
    qint64 lastPrinted = 0;
    QObject::connect(&loader, &ModelAssets::changed, &loader, [&] {
        const QString s = loader.status();
        if (loader.downloading() && !s.isEmpty() && !statuses.contains(s.section(QLatin1Char(' '), 0, 2))) {
            statuses << s.section(QLatin1Char(' '), 0, 2);
            std::printf("  status: %s\n", qPrintable(s));
        }
        if (seen && loader.downloading() && !seen->contains(s)) *seen << s;
        if (loader.received() - lastPrinted >= 100'000'000) {
            lastPrinted = loader.received();
            std::printf("  %lld / %lld MB\n", loader.received() / 1'000'000, loader.totalBytes() / 1'000'000);
        }
        std::fflush(stdout);
    });
    loader.download();
    const bool finished = QTest::qWaitFor([&] { return !loader.downloading(); }, limit);
    if (!finished) loader.cancel();
    finalStatus = loader.status();
    std::printf("  final status: %s\n", qPrintable(finalStatus));
    return finished && loader.installed();
}

bool allVerified(const QString& root, bool contents) {
    bool ok = true;
    for (const auto& file : faceSwapModelFiles()) {
        const bool good = ModelAssets::verify(root, file.asset, contents);
        std::printf("  %-26s %10lld bytes  %s %s\n", file.asset.destination, QFileInfo(ModelAssets::path(root, file.asset)).size(),
                    good ? "verified" : "BAD", contents ? "(size + SHA-256)" : "(size)");
        ok = ok && good;
    }
    return ok;
}

bool truncate(const QString& path) {
    QFile f(path);
    return f.open(QIODevice::ReadWrite) && f.resize(f.size() / 2);
}

// The editor's rule (bridge/FaceSwap.cpp missingFaceSwapModels): a downloaded
// file whose size is wrong counts as missing.
bool editorSeesDamage(const QString& root, const ModelAsset& asset) {
    return QFileInfo::exists(ModelAssets::path(root, asset)) && !ModelAssets::verify(root, asset, false);
}
} // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    if (argc < 2) {
        std::fprintf(stderr, "usage: veyra_face_swap_fetch_tests <folder>\n");
        return 2;
    }
    const QString root = QDir(QString::fromLocal8Bit(argv[1])).absolutePath();
    QDir().mkpath(root);
    const auto files = faceSwapModelFiles();
    std::vector<ModelAsset> assets;
    qint64 total = 0;
    for (const auto& f : files) { assets.push_back(f.asset); total += f.asset.bytes; }
    check(files.size() == 4, "four model files are listed");
    std::printf("total %lld bytes\n", total);

    // 1. Everything from the publisher.
    QString status;
    const auto started = std::chrono::steady_clock::now();
    const bool installed = fetch(root, assets, status, std::chrono::minutes(40));
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started).count();
    std::printf("download took %lld s\n", static_cast<long long>(seconds));
    check(installed, "all four files download and install");
    check(allVerified(root, true), "all four files match their pinned size and SHA-256");

    // 2. One file cut short: found by the size check, fetched again; the others stay.
    const ModelAsset& damaged = assets[2];
    const QString damagedPath = ModelAssets::path(root, damaged);
    std::vector<QDateTime> before;
    for (const auto& a : assets) before.push_back(QFileInfo(ModelAssets::path(root, a)).lastModified());
    check(truncate(damagedPath), "a file is cut to half its size");
    check(editorSeesDamage(root, damaged), "the editor's size check reports the cut file as missing");
    check(!ModelAssets::verify(root, damaged, false), "the cut file fails verification");
    check(fetch(root, assets, status, std::chrono::minutes(15)), "the download run installs again");
    check(ModelAssets::verify(root, damaged, true), "the cut file is fetched again and matches its SHA-256");
    bool othersKept = true;
    for (size_t i = 0; i < assets.size(); ++i)
        if (i != 2) othersKept = othersKept && QFileInfo(ModelAssets::path(root, assets[i])).lastModified() == before[i];
    check(othersKept, "the intact files are not downloaded again");

    // 3. The primary source refused: the publisher's mirror delivers the same file.
    QTcpServer refusing;
    check(refusing.listen(QHostAddress::LocalHost), "a refusing local endpoint listens");
    QObject::connect(&refusing, &QTcpServer::newConnection, &refusing, [&] {
        auto* socket = refusing.nextPendingConnection();
        QObject::connect(socket, &QTcpSocket::readyRead, socket, [socket] {
            socket->readAll();
            socket->write("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            socket->disconnectFromHost();
        });
        QObject::connect(socket, &QTcpSocket::disconnected, socket, &QObject::deleteLater);
    });
    const QByteArray refused = "http://127.0.0.1:" + QByteArray::number(refusing.serverPort()) + "/asset";
    std::vector<ModelAsset> mirrored{damaged};
    mirrored[0].url = refused.constData();
    check(truncate(damagedPath), "the file is cut again");
    QStringList mirrorStatuses;
    check(fetch(root, mirrored, status, std::chrono::minutes(15), &mirrorStatuses), "the mirror run installs");
    check(mirrorStatuses.join(QLatin1Char('|')).contains(QStringLiteral("huggingface.co")), "the download names the mirror while it runs");
    check(ModelAssets::verify(root, damaged, true), "the mirror's file matches the pinned SHA-256");
    check(allVerified(root, true), "all four files verify at the end");

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
