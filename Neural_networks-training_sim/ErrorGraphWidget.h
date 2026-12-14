#pragma once

#include <QWidget>
#include <vector>

class ErrorGraphWidget : public QWidget
{
    Q_OBJECT
public:
    explicit ErrorGraphWidget(QWidget* parent = nullptr);

    void setErrorHistory(const double* history, int count);
    void clear();

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::vector<double> errors;

    static QString formatValue(double value);
};
