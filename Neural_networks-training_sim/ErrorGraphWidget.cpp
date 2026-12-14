#include "ErrorGraphWidget.h"
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <algorithm>
#include <cmath>

ErrorGraphWidget::ErrorGraphWidget(QWidget* parent) : QWidget(parent)
{
    setMinimumSize(460, 230);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setAutoFillBackground(false);
}

void ErrorGraphWidget::setErrorHistory(const double* history, int count)
{
    errors.clear();
    if (history && count > 0)
        errors.assign(history, history + count);
    update();
}

void ErrorGraphWidget::clear()
{
    errors.clear();
    update();
}

QString ErrorGraphWidget::formatValue(double value)
{
    const double absVal = std::abs(value);
    if (absVal == 0.0)
        return "0";
    if (absVal >= 1000.0 || absVal < 0.001)
        return QString::number(value, 'e', 2);
    if (absVal >= 10.0)
        return QString::number(value, 'f', 1);
    return QString::number(value, 'f', 3);
}

void ErrorGraphWidget::paintEvent(QPaintEvent* /*event*/)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    // Card background & border
    painter.fillRect(rect(), Qt::white);
    painter.setPen(QPen(QColor(200, 206, 214), 1));
    painter.drawRect(rect().adjusted(0, 0, -1, -1));

    const int leftMargin = 62;
    const int rightMargin = 16;
    const int topMargin = 50;
    const int bottomMargin = 30;
    const QRect plotRect(leftMargin,
                         topMargin,
                         width() - leftMargin - rightMargin,
                         height() - topMargin - bottomMargin);

    // Header title
    QFont titleFont = font();
    titleFont.setPointSize(9);
    titleFont.setBold(true);
    painter.setFont(titleFont);
    painter.setPen(QColor(30, 41, 59));
    painter.drawText(QRect(12, 5, width() - 24, 18), Qt::AlignLeft | Qt::AlignVCenter, "Error History (Total Error vs Epoch)");

    if (errors.empty())
    {
        // Subtle empty plot frame
        painter.setPen(QPen(QColor(226, 232, 240), 1));
        painter.drawRect(plotRect);

        QFont emptyFont = font();
        emptyFont.setPointSize(9);
        painter.setFont(emptyFont);
        painter.setPen(QColor(148, 163, 184));
        painter.drawText(plotRect, Qt::AlignCenter, "Train the network to visualize error decay over epochs");
        return;
    }

    const int count = static_cast<int>(errors.size());
    double minErr = errors[0];
    double maxErr = errors[0];
    for (int i = 1; i < count; i++)
    {
        if (std::isfinite(errors[i]))
        {
            if (errors[i] < minErr) minErr = errors[i];
            if (errors[i] > maxErr) maxErr = errors[i];
        }
    }

    // Header summary metrics (second line so it never overlaps title on narrower panels)
    QFont statsFont = font();
    statsFont.setPointSize(8);
    painter.setFont(statsFont);
    painter.setPen(QColor(71, 85, 105));
    const QString statsText = QString("Start: %1   |   Final: %2   |   Epochs: %3")
        .arg(formatValue(errors.front()))
        .arg(formatValue(errors.back()))
        .arg(count);
    painter.drawText(QRect(12, 23, width() - 24, 16), Qt::AlignLeft | Qt::AlignVCenter, statsText);

    const double yLow = 0.0;
    double yHigh = (maxErr > 0.0) ? maxErr * 1.05 : 1.0;
    if (yHigh - yLow < 1e-12)
        yHigh = yLow + 1.0;

    auto mapX = [&](int idx) -> double {
        if (count <= 1)
            return plotRect.left() + plotRect.width() * 0.5;
        return plotRect.left() + (static_cast<double>(idx) / (count - 1)) * plotRect.width();
    };

    auto mapY = [&](double val) -> double {
        double clamped = std::clamp(val, yLow, yHigh);
        double norm = (clamped - yLow) / (yHigh - yLow);
        return plotRect.bottom() - norm * plotRect.height();
    };

    // Horizontal grid lines & Y tick labels
    QFont tickFont = font();
    tickFont.setPointSize(8);
    painter.setFont(tickFont);

    auto formatTick = [&](double val) -> QString {
        if (std::abs(val) < 1e-12)
            return "0";
        if (yHigh >= 100.0)
            return QString::number(val, 'f', 0);
        if (yHigh >= 10.0)
            return QString::number(val, 'f', 1);
        if (yHigh >= 1.0)
            return QString::number(val, 'f', 2);
        if (yHigh >= 0.01)
            return QString::number(val, 'f', 3);
        return QString::number(val, 'e', 2);
    };

    const int yTicks = 4;
    for (int i = 0; i <= yTicks; i++)
    {
        const double frac = static_cast<double>(i) / yTicks;
        const double val = yLow + frac * (yHigh - yLow);
        const int yPos = static_cast<int>(std::round(plotRect.bottom() - frac * plotRect.height()));

        painter.setPen(QPen(QColor(232, 236, 242), 1, Qt::DashLine));
        painter.drawLine(plotRect.left(), yPos, plotRect.right(), yPos);

        painter.setPen(QColor(71, 85, 105));
        painter.drawText(QRect(4, yPos - 8, leftMargin - 10, 16),
                         Qt::AlignRight | Qt::AlignVCenter,
                         formatTick(val));
    }

    // Vertical grid lines & X tick labels
    const int xTicks = (count == 1) ? 0 : std::min(5, count - 1);
    if (xTicks == 0)
    {
        const int xPos = static_cast<int>(std::round(mapX(0)));
        painter.setPen(QColor(71, 85, 105));
        painter.drawText(QRect(xPos - 25, plotRect.bottom() + 4, 50, 16), Qt::AlignCenter, "1");
    }
    else
    {
        for (int i = 0; i <= xTicks; i++)
        {
            const int idx = static_cast<int>(std::round((static_cast<double>(i) / xTicks) * (count - 1)));
            const int xPos = static_cast<int>(std::round(mapX(idx)));

            painter.setPen(QPen(QColor(232, 236, 242), 1, Qt::DashLine));
            painter.drawLine(xPos, plotRect.top(), xPos, plotRect.bottom());

            painter.setPen(QColor(71, 85, 105));
            painter.drawText(QRect(xPos - 35, plotRect.bottom() + 4, 70, 16),
                             Qt::AlignCenter,
                             QString::number(idx + 1));
        }
    }

    // X-axis caption
    painter.setPen(QColor(100, 116, 139));
    painter.drawText(QRect(plotRect.left(), height() - 14, plotRect.width(), 14),
                     Qt::AlignCenter,
                     "Epoch");

    // Axes lines
    painter.setPen(QPen(QColor(51, 65, 85), 1.5));
    painter.drawLine(plotRect.left(), plotRect.top(), plotRect.left(), plotRect.bottom());
    painter.drawLine(plotRect.left(), plotRect.bottom(), plotRect.right(), plotRect.bottom());

    // Build curve path (bucket min/max downsampling when epochs >> pixel width)
    QPainterPath linePath;
    const int maxPoints = plotRect.width() * 2;

    if (count == 1)
    {
        const double px = mapX(0);
        const double py = mapY(errors[0]);
        painter.setBrush(QColor(37, 99, 235));
        painter.setPen(Qt::NoPen);
        painter.drawEllipse(QPointF(px, py), 4.0, 4.0);
        return;
    }

    if (count <= maxPoints)
    {
        linePath.moveTo(mapX(0), mapY(errors[0]));
        for (int i = 1; i < count; i++)
            linePath.lineTo(mapX(i), mapY(errors[i]));
    }
    else
    {
        const int buckets = plotRect.width();
        bool started = false;
        for (int b = 0; b < buckets; b++)
        {
            const int startIdx = static_cast<int>((static_cast<long long>(b) * count) / buckets);
            const int endIdx = std::max(startIdx + 1, static_cast<int>((static_cast<long long>(b + 1) * count) / buckets));
            int minIdx = startIdx;
            int maxIdx = startIdx;
            for (int i = startIdx + 1; i < endIdx && i < count; i++)
            {
                if (errors[i] < errors[minIdx]) minIdx = i;
                if (errors[i] > errors[maxIdx]) maxIdx = i;
            }
            const int firstIdx = std::min(minIdx, maxIdx);
            const int secondIdx = std::max(minIdx, maxIdx);

            if (!started)
            {
                linePath.moveTo(mapX(firstIdx), mapY(errors[firstIdx]));
                started = true;
            }
            else
            {
                linePath.lineTo(mapX(firstIdx), mapY(errors[firstIdx]));
            }
            if (secondIdx != firstIdx)
                linePath.lineTo(mapX(secondIdx), mapY(errors[secondIdx]));
        }
        linePath.lineTo(mapX(count - 1), mapY(errors[count - 1]));
    }

    // Subtle shaded area beneath error curve
    QPainterPath areaPath = linePath;
    areaPath.lineTo(mapX(count - 1), plotRect.bottom());
    areaPath.lineTo(mapX(0), plotRect.bottom());
    areaPath.closeSubpath();

    QLinearGradient grad(0, plotRect.top(), 0, plotRect.bottom());
    grad.setColorAt(0.0, QColor(37, 99, 235, 55));
    grad.setColorAt(1.0, QColor(37, 99, 235, 6));
    painter.fillPath(areaPath, grad);

    // Main error curve
    painter.setPen(QPen(QColor(37, 99, 235), 2.0));
    painter.drawPath(linePath);

    // Highlight final epoch point
    const QPointF lastPt(mapX(count - 1), mapY(errors[count - 1]));
    painter.setBrush(QColor(37, 99, 235));
    painter.setPen(QPen(Qt::white, 1.5));
    painter.drawEllipse(lastPt, 3.5, 3.5);
}
